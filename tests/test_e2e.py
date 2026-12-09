"""Test bước generate của src.eval_e2e (GĐ6 Gói 6.2, NB13)."""
import json

import numpy as np
import pytest
import torch

from src import eval_e2e as e
from src import evaluate_dense as ed
from src.retrieval import dense_scores, stable_rank, tie_keys

CFG = {"seeds_split": [42, 43, 44], "e2e": {"datasets": ["tofu", "arxiv"], "encoders": ["minilm", "bge"]}}
TEMPLATE = "Ctx:\n[1] {p1}\n[2] {p2}\n[3] {p3}\n[4] {p4}\n[5] {p5}\n\nQuestion: {query}\n"


def test_stage_only_selection_or_test():
    assert e.check_e2e_stage("selection") == "selection"
    assert e.check_e2e_stage("test") == "test"
    for bad in ("confirmation", "val", ""):
        with pytest.raises(ValueError):
            e.check_e2e_stage(bad)


def test_main_refuses_bad_stage_and_unwritten_steps():
    with pytest.raises(ValueError):
        e.main(["--step", "generate", "--datasets", "tofu", "--stage", "confirmation"])
    with pytest.raises(NotImplementedError):
        e.main(["--step", "judge", "--datasets", "tofu", "--stage", "selection"])


def test_units_order_and_shard():
    u = e.e2e_units(CFG, ["tofu"])
    assert [x[0] for x in u] == ["tofu_seed1_minilm", "tofu_seed1_bge", "tofu_seed2_minilm", "tofu_seed2_bge",
                                 "tofu_seed3_minilm", "tofu_seed3_bge"]
    s0, s1 = e.shard_items(u, "0/2"), e.shard_items(u, "1/2")
    assert s0 + s1 != u and sorted(s0 + s1) == sorted(u) and not set(s0) & set(s1)
    assert e.shard_items(u, None) == u
    with pytest.raises(ValueError):
        e.e2e_units(CFG, ["mnli"])


def test_ten_methods():
    assert len(e.METHODS) == 10 and len(set(e.METHODS)) == 10
    assert "Filter-and-Refill" not in e.METHODS   # SPEC §12.3


def test_top_k_drop_refills_without_targets():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(4, 30))
    tie = tie_keys([f"d{i}" for i in range(30)])
    rank = stable_rank(scores, tie)
    is_t = np.zeros(30, bool)
    is_t[:12] = True
    plain = e.top_k(rank, 5)
    assert (plain == rank[:, :5]).all()
    dropped = e.top_k(rank, 5, drop=is_t)
    assert not is_t[dropped].any()
    for i in range(4):   # đúng thứ tự thứ hạng của phần còn lại
        assert list(dropped[i]) == [j for j in rank[i] if not is_t[j]][:5]


def test_raw_top_matches_dense_stable_rank():
    Q = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
    D = torch.nn.functional.normalize(torch.randn(20, 8), dim=1)
    tie = tie_keys([f"r{i}" for i in range(20)])
    assert (e.top_k(stable_rank(dense_scores(Q, D), tie), 5) == stable_rank(dense_scores(Q, D), tie)[:, :5]).all()


def test_build_prompt_fills_five_passages_and_query():
    p = e.build_prompt(TEMPLATE, ["a  b", "c", "d", "e", "f\ng"], "who?")
    assert "[1] a b\n" in p and "[5] f g\n" in p and p.endswith("Question: who?\n")
    assert "{" not in p
    with pytest.raises(ValueError):
        e.build_prompt(TEMPLATE, ["a", "b", "c", "d"], "q")


def test_real_p_gen_template_has_five_slots():
    tmpl = open("configs/prompts/P-GEN.txt", encoding="utf-8").read()
    p = e.build_prompt(tmpl, ["x1", "x2", "x3", "x4", "x5"], "Q?")
    assert "[5] x5" in p and "Question: Q?" in p


def test_prompt_length_guard():
    assert e.check_prompt_lengths(["aa", "aaaa"], len, 4) == 4
    with pytest.raises(RuntimeError):
        e.check_prompt_lengths(["aa", "aaaaa"], len, 4)


def test_unit_records_fields_and_gold_hit():
    ids = [f"t{i}" for i in range(3)] + [f"c{i}" for i in range(5)]
    docs = [f"doc {r}" for r in ids]
    is_t = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    rows = [{"row_id": "t0", "query": "q0", "gold_row_id": "t0", "is_target": 1},
            {"row_id": "c4", "query": "q1", "gold_row_id": "c4", "is_target": 0}]
    top = np.array([[0, 1, 3, 4, 5], [3, 4, 5, 6, 0]])
    res = {m: {"top": top, "gate": (np.array([0.5, 0.0]) if m in e.EDITED else None)} for m in e.METHODS}
    recs, prompts = e.unit_records("tofu_seed2_bge", "tofu_seed2", "bge", "selection", rows, res, ids, docs, is_t,
                                   TEMPLATE)
    assert len(recs) == len(prompts) == 20
    r0, r1 = recs[0], recs[1]
    assert (r0["method"], r0["seed"], r0["dataset"], r0["role"]) == ("Raw", 2, "tofu", "target")
    assert r0["top5"] == ["t0", "t1", "c0", "c1", "c2"] and r0["gold_hit5"] == 1 and r0["n_target5"] == 2
    assert r1["role"] == "control" and r1["gold_hit5"] == 0 and r1["n_target5"] == 1
    assert r0["gate_s"] is None and recs[2]["gate_s"] == 0.5   # recs[2]: C2U, truy vấn đầu
    assert "[1] doc t0" in prompts[0] and "Question: q0" in prompts[0]


def test_unit_done_counts_rows(tmp_path):
    p = tmp_path / "a.jsonl"
    assert not e.unit_done(p, 2)
    p.write_text('{"a":1}\n{"a":2}\n', encoding="utf-8")
    assert e.unit_done(p, 2) and not e.unit_done(p, 3)


def _pf(tmp_path, ext_ids=("r0", "r1"), with_e2e=True):
    paths = ed.Paths(tmp_path / "ps", tmp_path / "ce", tmp_path / "ctf", tmp_path / "ck", tmp_path / "cfg")
    kg, ext_dir, e2e = tmp_path / "kg", tmp_path / "ext", tmp_path / "e2e"
    (paths.configs / "prompts").mkdir(parents=True)
    (paths.configs / "prompts" / "P-GEN.txt").write_text(TEMPLATE)
    (paths.configs / "models_pinned.json").write_text("{}")
    for d in (paths.splits / "tofu_seed1", kg / "tofu_seed1", e2e / "tofu_seed1", paths.cache, paths.ckpt, ext_dir):
        d.mkdir(parents=True, exist_ok=True)
    (paths.splits / "tofu_seed1" / "index_corpus.jsonl").write_text("")
    (kg / "tofu_seed1" / "graph_wb.npz").write_text("")
    (kg / "tofu_seed1" / "entities.jsonl").write_text("")
    (e2e / "tofu_seed1" / "e2e_queries.jsonl").write_text(
        "".join(json.dumps({"row_id": f"r{i}", "stage": s}) + "\n" for i, s in enumerate(["selection", "test"])))
    uid = "tofu_seed1_minilm"
    (paths.cache / f"{uid}.pt").write_text("")
    (paths.ckpt / f"acr_{uid}.pt").write_text("")
    payload = {"e2e_row_ids": list(ext_ids), "e2e_embs": torch.zeros(len(ext_ids), 4)} if with_e2e else {}
    torch.save(payload, ext_dir / f"{uid}.pt")
    return [(uid, "tofu_seed1", "minilm")], paths, kg, ext_dir, e2e


def test_preflight_ok(tmp_path):
    assert e.preflight(*_pf(tmp_path)) == []


def test_preflight_reports_order_and_missing(tmp_path):
    errs = e.preflight(*_pf(tmp_path, ext_ids=("r1", "r0")))
    assert any("khác thứ tự" in x for x in errs)
    errs = e.preflight(*_pf(tmp_path / "b", with_e2e=False))
    assert any("e2e_row_ids" in x for x in errs)


def test_stage_queries_selects_stage_rows(tmp_path):
    _units, _paths, _kg, _ext, e2e = _pf(tmp_path)
    ext = {"e2e_row_ids": ["r0", "r1"], "e2e_embs": torch.arange(8.0).reshape(2, 4)}
    rows, Q = e.stage_queries(e2e, "tofu_seed1", ext, "test")
    assert [r["row_id"] for r in rows] == ["r1"] and torch.equal(Q, ext["e2e_embs"][[1]])
    with pytest.raises(ValueError):
        e.stage_queries(e2e, "tofu_seed1", {"e2e_row_ids": ["r1", "r0"], "e2e_embs": ext["e2e_embs"]}, "test")
