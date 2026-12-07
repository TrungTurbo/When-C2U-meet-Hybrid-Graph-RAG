"""Test GĐ2 (ACR): seed, chia 90/10, bốc d⁻, loss, huấn luyện, tái lập, tổng hợp (SPEC §2.4, §7, §15.2, §18.4)."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from src import train_acr as T
from src.acr_dataset import derive_seed, load_unit_data, np_rng, parse_split_name, sample_negatives, split_train_val
from src.acr_model import ACR, atom_count, loss_terms
from src.split_units import compute_text_hash

REPO = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))
ACR_CFG = CFG["acr"]


def test_derive_seed_fixed_values():
    # Khóa giá trị: đổi cách sinh seed là đổi mọi checkpoint (ĐX-02).
    assert derive_seed(1, "tofu", "acr_split") == 2185342370
    assert derive_seed(2, "arxiv_multi", "minilm", "acr_init") == 3969774796
    assert derive_seed(1, "tofu", "acr_neg", 0) != derive_seed(1, "tofu", "acr_neg", 1)


def test_parse_split_name():
    assert parse_split_name("arxiv_multi_seed2") == ("arxiv_multi", 2)
    assert parse_split_name("tofu_seed1") == ("tofu", 1)
    with pytest.raises(ValueError):
        parse_split_name("tofu")


def test_atom_count_matches_spec_table():
    assert atom_count(ACR_CFG, "arxiv", "qwen3") == 64
    assert atom_count(ACR_CFG, "arxiv_multi", "minilm") == 64
    assert [atom_count(ACR_CFG, "mnli", e) for e in ("minilm", "bge", "e5", "qwen3")] == [768, 1536, 1536, 2048]


def test_split_train_val_by_row():
    tr, va = split_train_val(1385, 0.1, np_rng(1, "tofu", "acr_split"))
    assert len(va) == 138 and len(tr) == 1247          # round(138.5) = 138 (làm tròn số chẵn của Python)
    assert set(tr).isdisjoint(va) and set(tr) | set(va) == set(range(1385))
    tr2, va2 = split_train_val(1385, 0.1, np_rng(1, "tofu", "acr_split"))
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)


def test_negatives_stay_in_part_and_differ_in_text():
    # Mô phỏng MNLI: 60 dòng chỉ có 6 văn bản tài liệu khác nhau (ĐX-11).
    hashes = [f"h{i % 6}" for i in range(60)]
    part = np.arange(10, 50)
    neg, redraws = sample_negatives(part, hashes, np_rng("t"))
    assert redraws > 0
    assert set(neg.tolist()) <= set(part.tolist())                 # chỉ bốc trong phần của mình
    assert all(n != p for n, p in zip(neg, part))
    assert all(hashes[n] != hashes[p] for n, p in zip(neg, part))
    neg2, r2 = sample_negatives(part, hashes, np_rng("t"))
    assert np.array_equal(neg, neg2) and r2 == redraws
    with pytest.raises(ValueError):
        sample_negatives(np.arange(5), ["x"] * 5, np_rng("t"))


def test_negatives_without_duplicates_never_redraw():
    # Bộ không có văn bản trùng: áp ĐX-11 hay không cũng cùng kết quả.
    neg, redraws = sample_negatives(np.arange(100), [str(i) for i in range(100)], np_rng("u"))
    assert redraws == 0


def test_loss_terms_match_spec_formula():
    g = torch.Generator().manual_seed(0)
    m = ACR(12, 8, g, ACR_CFG["tau"], ACR_CFG["norm_eps"])
    with torch.no_grad():
        m.W.add_(0.05 * torch.randn(8, 8, generator=g))
    q, p, n = (F.normalize(torch.randn(5, 8, generator=g), dim=1) for _ in range(3))
    terms = loss_terms(m, q, p, n, ACR_CFG)

    A = F.normalize(m.A_raw, dim=1)
    def fwd(X):
        Wt = torch.softmax(((X @ m.W) @ A.T) / 0.1, dim=1)
        R = Wt @ A
        return R / (R.norm(dim=1, keepdim=True) + 1e-8), Wt
    (Zq, Wq), (Zp, Wp), (Zn, Wn) = fwd(q), fwd(p), fwd(n)
    cos = lambda a, b: F.cosine_similarity(a, b, dim=1)  # noqa: E731
    tri = torch.relu(0.3 - cos(Zq, Zp) + cos(Zq, Zn))
    align = sum(1 - cos(Z, X) for Z, X in ((Zq, q), (Zp, p), (Zn, n)))
    ent = sum(-(Wx * torch.log(Wx + 1e-12)).sum(1) for Wx in (Wq, Wp, Wn))
    assert torch.allclose(terms["total"], tri + 1.0 * align + 0.02 * ent, atol=1e-6)
    assert torch.allclose(terms["ent"], ent) and torch.allclose(terms["align"], align)
    assert torch.allclose(Wq.sum(1), torch.ones(5))
    assert torch.allclose(m.atoms().norm(dim=1), torch.ones(12), atol=1e-6)


# ------------------------------------------------------------------ dữ liệu giả cho huấn luyện end-to-end

ENCODERS = ["minilm", "bge"]


def _write_unit(ws: Path, split: str, n: int, dim: int, dup_docs: bool, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    sd = ws / "processed_splits" / split
    sd.mkdir(parents=True)
    docs = [f"doc {i // 3 if dup_docs else i}" for i in range(n)]
    rows = [{"row_id": f"{split}_{i}", "query": f"q {i}", "document": docs[i], "is_target": int(i % 4 == 0),
             "label": "x", "control_label": "x"} for i in range(n)]
    (sd / "train_acr.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for enc in ENCODERS:
        centers = F.normalize(torch.randn(4, dim, generator=g), dim=1)   # 4 cụm ≤ số atom nhỏ nhất (6)
        topic = torch.arange(n) % 4
        d = F.normalize(centers[topic] + 0.3 * torch.randn(n, dim, generator=g), dim=1)
        if dup_docs:
            d = d[(torch.arange(n) // 3) * 3]          # văn bản trùng → embedding trùng
        q = F.normalize(d + 0.3 * torch.randn(n, dim, generator=g), dim=1)
        (ws / "cache_embeddings").mkdir(exist_ok=True)
        torch.save({"train_q_embs": q, "train_d_embs": d, "train_row_ids": [r["row_id"] for r in rows]},
                   ws / "cache_embeddings" / f"{split}_{enc}.pt")


@pytest.fixture
def ws(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "configs").mkdir(parents=True)
    cfg = json.loads(json.dumps(CFG))
    cfg["encoders"] = ENCODERS
    cfg["acr"]["N"] = {"arxiv": 6, "arxiv_multi": 6, "default": {"minilm": 24, "bge": 24}}
    cfg["acr"]["lr"] = 0.02   # dữ liệu giả nhỏ, ít epoch: lr lớn để loss kịp giảm (dữ liệu thật dùng 1e-3)
    (ws / "configs" / "base.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    _write_unit(ws, "tofu_seed1", 120, 16, False, 1)
    _write_unit(ws, "mnli_seed1", 120, 16, True, 2)
    _write_unit(ws, "arxiv_seed2", 100, 16, False, 3)
    monkeypatch.chdir(ws)
    n0 = torch.get_num_threads()   # trả lại số luồng sau test để set_num_threads(1) không rò sang test khác
    yield ws
    torch.set_num_threads(n0)
    torch.use_deterministic_algorithms(False)


def test_resolve_units_and_shards_cover_all_once(ws):
    units = T.resolve_units(["all"], Path("processed_splits"), ENCODERS)
    assert len(units) == 6 and units[0][2] == "bge"            # xếp theo (encoder, split)
    shards = [[u for j, u in enumerate(units) if j % 4 == i] for i in range(4)]
    assert sorted(u for s in shards for u in s) == sorted(units)
    with pytest.raises(ValueError):
        T.resolve_units(["nope_seed1_minilm"], Path("processed_splits"), ENCODERS)


def test_load_unit_data_rejects_other_split(ws):
    shutil.copy(ws / "cache_embeddings" / "tofu_seed1_minilm.pt", ws / "cache_embeddings" / "x.pt")
    with pytest.raises(ValueError, match="train_row_ids"):
        load_unit_data(ws / "processed_splits" / "mnli_seed1", ws / "cache_embeddings" / "x.pt")


def test_train_all_units_resume_reproduce_and_summary(ws):
    for i in range(3):    # 3 shard như notebook
        T.run_training(["all"], 4, None, f"{i}/3")
        T.run_training(["all"], 1, "ep1", f"{i}/3")
    ck = Path("checkpoints")
    assert len(list(ck.glob("acr_*_ep1.pt"))) == 6 and len(list(ck.glob("acr_*.pt"))) == 12
    assert torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled()

    c = torch.load(ck / "acr_mnli_seed1_minilm.pt", weights_only=False)
    assert [h["epoch"] for h in c["history"]][0] == 0           # epoch 0 = trước khi huấn luyện
    assert c["A"].shape == (24, 16) and c["W"].shape == (16, 16)
    assert torch.allclose(c["A"].norm(dim=1), torch.ones(24), atol=1e-5)
    assert c["n_train"] == 108 and c["n_val"] == 12
    assert sum(h["neg_redraws"] for h in c["history"]) > 0      # MNLI giả có văn bản trùng → có bốc lại
    assert c["history"][c["best_epoch"]]["val"]["total"] == min(h["val"]["total"] for h in c["history"][1:])
    assert c["cpu"]["num_threads"] == 1 and c["train_acr_sha256"] and c["cache_sha256"]
    assert torch.load(ck / "acr_arxiv_seed2_bge.pt", weights_only=False)["A"].shape == (6, 16)

    # bản ep1 = đúng epoch 1 của bản chính (cùng seed)
    e1 = torch.load(ck / "acr_mnli_seed1_minilm_ep1.pt", weights_only=False)
    assert e1["history"] == c["history"][:2] and e1["best_epoch"] == 1 and e1["tag"] == "ep1"

    # chạy lại: bỏ qua unit đã có file
    mtime = (ck / "acr_tofu_seed1_bge.pt").stat().st_mtime_ns
    assert T.run_training(["all"], 4, None, None) == []
    assert (ck / "acr_tofu_seed1_bge.pt").stat().st_mtime_ns == mtime

    # huấn luyện lại (không chia shard) → giống từng bit
    T.run_training(["mnli_seed1_minilm"], 4, None, None, ckpt_dir=Path("rerun"))
    res = T.compare_checkpoints(c, torch.load("rerun/acr_mnli_seed1_minilm.pt", weights_only=False))
    assert res["same_cpu"] and res["bit_identical"] and res["ok"]

    # Unit arxiv giả (N = 6 atom, val 10 dòng) quá nhỏ để chắc chắn loss giảm sau vài epoch; nên ở đây chỉ kiểm
    # phần cấu trúc cho mọi unit, còn "loss giảm" kiểm trên các unit N > d. Phát hiện lỗi: test riêng bên dưới.
    T.run_summary()
    rows = list(csv.DictReader(open(ck / T.SUMMARY_FILE, encoding="utf-8")))
    assert len(rows) == 12
    assert all(r[k] == "True" for r in rows for k in ("ok_finite", "ok_shape", "ok_row_norm"))
    assert all(r["ok"] == "True" for r in rows if not r["unit_id"].startswith("arxiv"))
    assert T.main(["--compare", str(ck / "acr_mnli_seed1_minilm.pt"), "rerun/acr_mnli_seed1_minilm.pt"]) == 0


def test_val_negatives_fixed_and_early_stopping(ws, monkeypatch):
    """d⁻ của val bốc một lần (epoch 0) rồi giữ nguyên; dừng sau 2 epoch không giảm; lấy epoch tốt nhất."""
    seen_val_negs = []
    scripted = iter([9.0, 9.0, 5.0, 4.0, 4.5, 4.2, 3.0])   # epoch0 (train, val), 1, 2, 3, 4, (5)
    real_eval = T.evaluate

    def fake_eval(model, q, d, idx, neg, cfg):
        out = real_eval(model, q, d, idx, neg, cfg)
        if len(idx) == 12:
            seen_val_negs.append(neg.copy())
        out["total"] = next(scripted)
        return out
    monkeypatch.setattr(T, "evaluate", fake_eval)
    T.set_deterministic()
    ck = T.train_unit("tofu_seed1_minilm", "tofu_seed1", "minilm", 10, yaml.safe_load(open("configs/base.yaml")),
                      Path("processed_splits"), Path("cache_embeddings"), log=lambda *_: None)
    assert [h["val"]["total"] for h in ck["history"]] == [9.0, 5.0, 4.0, 4.5, 4.2]
    assert ck["best_epoch"] == 2 and ck["epochs_run"] == 4 and ck["stopped_early"]
    assert len(seen_val_negs) == 5 and all(np.array_equal(v, seen_val_negs[0]) for v in seen_val_negs)


def test_summary_flags_loss_not_below_epoch0(ws):
    T.run_training(["tofu_seed1_minilm"], 2, None, None)
    p = Path("checkpoints/acr_tofu_seed1_minilm.pt")
    c = torch.load(p, weights_only=False)
    c["history"][0]["val"]["total"] = -1.0
    torch.save(c, p)
    assert T.run_summary() == 1
    row = next(csv.DictReader(open("checkpoints/" + T.SUMMARY_FILE, encoding="utf-8")))
    assert row["ok_loss_below_ep0"] == "False"


def test_compare_tolerance_depends_on_cpu():
    base = {"A": torch.zeros(3, 4), "W": torch.eye(4), "history": [{"val": {"total": 1.0}}],
            "train_acr_sha256": "s", "cache_sha256": "c", "best_epoch": 1,
            "cpu": {"torch_cpu_capability": "AVX512", "model_name": "X"}}
    near = {**base, "A": base["A"] + 1e-6, "history": [{"val": {"total": 1.0 + 1e-7}}]}
    assert not T.compare_checkpoints(base, near)["ok"]              # cùng CPU: phải giống từng bit
    other = {**near, "cpu": {"torch_cpu_capability": "AVX2", "model_name": "Y"}}
    r = T.compare_checkpoints(base, other)
    assert r["ok"] and not r["bit_identical"]                        # khác CPU: lệch nhỏ chấp nhận được
    far = {**other, "A": base["A"] + 1e-2}
    assert not T.compare_checkpoints(base, far)["ok"]
