"""Test GĐ4 (Dense): chỉ số, bootstrap, baseline, quy tắc chọn gate, ô biến đổi, endpoint đa khái niệm.

Chỉ dùng dữ liệu tổng hợp nhỏ (chạy vài giây, không cần output Kaggle). Chạy trên dữ liệu thật thì dùng chính các
module qua NB07.
"""
from __future__ import annotations

import copy
import csv
import math

import numpy as np
import pytest
import torch

from src import ablation_acr, baselines as bl, evaluate_dense as ed, evaluate_multi as em, evaluate_transforms as et
from src import metrics as mt
from tests.test_dry_run import BASE, C2U, _synthetic, _unit

RETR = {"k_hit": 5, "k_attack": 10, "cer": {"budget_tokens": 10, "max_docs": 6}}


def _cfg(B: int = 400) -> dict:
    cfg = copy.deepcopy(BASE)
    cfg["bootstrap"]["B"] = B
    return cfg


# ============================================================================ stage test bị khóa (SPEC §0.2 quy tắc 5)

def test_check_stage():
    assert mt.check_stage("selection") == "val"
    assert mt.check_stage("confirmation") == "confirm"
    with pytest.raises(RuntimeError):
        mt.check_stage("test")
    with pytest.raises(ValueError):
        mt.check_stage("val")


@pytest.mark.parametrize("call", [
    lambda: ed.run(["selection", "test"], None, None, None, None),
    lambda: et.run(["test"], None, None, None, None),
    lambda: em.run(["confirmation", "test"], None, None, None, None),
    lambda: ablation_acr.run("test", None, None, None, None, False),
])
def test_modules_refuse_test_stage(call):
    with pytest.raises(RuntimeError, match="test"):
        call()


# ============================================================================ chỉ số theo truy vấn (SPEC §9.1–9.2)

def test_cer_flags_budget_partial_last_doc_and_max_docs():
    ntok = np.array([4, 4, 4, 4, 4, 4])
    is_t = np.array([False, False, True, False, False, True])
    # tổng token trước tài liệu: 0, 4, 8, 12 … → ba tài liệu đầu được vào (tài liệu thứ 3 vào một phần)
    assert mt.cer_flags(np.array([[0, 1, 2, 3]]), ntok, is_t, 10, 50).tolist() == [True]
    assert mt.cer_flags(np.array([[0, 1, 3, 2]]), ntok, is_t, 10, 50).tolist() == [False]
    # giới hạn số tài liệu cắt trước ngân sách token
    assert mt.cer_flags(np.array([[0, 1, 2]]), ntok, is_t, 1000, 2).tolist() == [False]


def _toy_index(seed: int = 0):
    """4 tài liệu target quanh e0, 12 tài liệu control (nhãn a/b) ở các hướng khác."""
    g = torch.Generator().manual_seed(seed)
    d = 8
    e0 = torch.zeros(d)
    e0[0] = 1
    T = _unit(e0 + 0.1 * torch.randn(4, d, generator=g))
    C = _unit(torch.randn(12, d, generator=g))
    embs = torch.cat([T, C]).float()
    n = len(embs)
    ids = [f"doc{i}" for i in range(n)]
    ix = mt.IndexView(embs=embs, tie=mt.tie_keys(ids), is_target=np.array([True] * 4 + [False] * 12),
                      label=np.array(["t"] * 4 + ["c"] * 12, dtype=object),
                      clab=np.array(["t"] * 4 + ["a", "b"] * 6, dtype=object), ntok=np.full(n, 4, np.int64))
    return ix, e0


def test_query_metrics_against_brute_force_and_refill():
    ix, e0 = _toy_index()
    g = torch.Generator().manual_seed(1)
    Q = _unit(torch.cat([e0[None], torch.randn(5, 8, generator=g)])).float()
    q_clab = np.array(["t", "a", "b", "a", "b", "a"], dtype=object)
    out = mt.query_metrics(ix, Q, q_clab, RETR)
    order = np.argsort(-(Q.double() @ ix.embs.double().T).numpy(), axis=1, kind="stable")
    t5 = order[:, :5]
    assert out["hit5_tgt"].tolist() == ix.is_target[t5].any(1).astype(float).tolist()
    assert np.allclose(out["d5"], ix.is_target[t5].mean(1))
    assert out["own5"].tolist() == (ix.clab[t5] == q_clab[:, None]).any(1).astype(float).tolist()
    assert out["own10"].tolist() == (ix.clab[order[:, :10]] == q_clab[:, None]).any(1).astype(float).tolist()
    assert out["d5"][0] == 0.8                         # truy vấn e0: 4 target trong Top-5
    assert out["_top5_n_target"][0] == 4
    assert np.isnan(out["hit5_concept"]).all()
    # Filter-and-Refill: bỏ target rồi bù bằng control theo đúng thứ hạng cũ
    drop = np.array([True, False, False, False, False, False])
    ref = mt.query_metrics(ix, Q, q_clab, RETR, drop_targets=drop)
    assert ref["hit5_tgt"][0] == 0 and ref["d5"][0] == 0 and ref["cer"][0] == 0
    ctrl_rank = [j for j in order[0] if not ix.is_target[j]][:5]
    assert ref["own5"][0] == float((ix.clab[ctrl_rank] == "t").any())
    for c in ("hit5_tgt", "own5", "d5", "cer"):
        assert ref[c][1:].tolist() == out[c][1:].tolist()     # dòng không bỏ thì như cũ
    # cos với μ_t của tài liệu target trong index
    mu = ix.embs.double().numpy()[:4].mean(0)
    assert np.isclose(out["cos_mu_t"][0], (Q[0].double().numpy() @ mu) / np.linalg.norm(mu))


def test_hit5_concept_and_edit_angle():
    ix, e0 = _toy_index()
    ix.label[:4] = ["x", "x", "y", "y"]
    Q = _unit(e0[None]).float()
    out = mt.query_metrics(ix, Q, np.array(["t"], dtype=object), RETR, q_concept=np.array(["y"], dtype=object))
    assert out["hit5_concept"].tolist() == [1.0]
    out = mt.query_metrics(ix, Q, np.array(["t"], dtype=object), RETR, q_concept=np.array(["z"], dtype=object))
    assert out["hit5_concept"].tolist() == [0.0]
    Q2 = Q.clone()
    assert mt.edit_angle(Q, Q2).tolist() == [0.0]


# ============================================================================ bootstrap (ĐX-13)

def test_bootstrap_deterministic_and_p_value():
    x = np.array([1.0, 2.0, 3.0, 0.5, 4.0])
    a = mt.bootstrap_mean(x, 500, mt.boot_seed("tofu", "selection", "C2U", "H5Drop"), [0.025, 0.975])
    b = mt.bootstrap_mean(x, 500, mt.boot_seed("tofu", "selection", "C2U", "H5Drop"), [0.025, 0.975])
    assert a == b
    assert a["estimate"] == x.mean() and a["n"] == 5
    assert a["p_one_sided"] == 1 / 501                 # mọi trung bình > 0
    assert a["ci_lo"] <= a["estimate"] <= a["ci_hi"]
    assert mt.boot_seed("tofu", "selection", "C2U", "H5Drop") != mt.boot_seed("tofu", "selection", "C2U", "CN")
    z = mt.bootstrap_mean(np.zeros(4), 100, 1, [0.025, 0.975])
    assert z["p_one_sided"] == 1.0                     # trung bình = 0 tính là ≤ 0
    assert math.isnan(mt.bootstrap_mean(np.zeros(0), 100, 1, [0.025, 0.975])["estimate"])


def test_seed_std():
    assert math.isclose(mt.seed_std(np.array([1.0, 1.0, 3.0, 3.0]), np.array([1, 1, 2, 2])), math.sqrt(2))
    assert math.isnan(mt.seed_std(np.array([1.0, 2.0]), np.array([1, 1])))


# ============================================================================ summarize: dấu, feasible, saturated

def _cols(n: int, **kw) -> dict[str, np.ndarray]:
    c = {k: np.zeros(n) for k in mt.QUERY_COLS}
    c.update({k: np.asarray(v, dtype=float) for k, v in kw.items()})
    return c


def _store(m_own5_ctrl: float, transforms=("standard",), stage="selection") -> mt.ResultStore:
    st = mt.ResultStore("dense", stage)
    role = np.array(["target", "target", "control", "control"])
    for seed in (1, 2):
        uq = mt.UnitQueries(f"tofu_seed{seed}_bge", "tofu", "bge", seed, ["r0", "r1", "r2", "r3"], role,
                            np.array(["t", "t", "a", "a"], dtype=object), None)
        for tf in transforms:
            st.add(uq, mt.MethodRows("Raw", tf, _cols(4, hit5_tgt=[1, 1, 0, 0], own5=[0, 0, 1, 1], d5=[.8, .6, 0, 0])))
            st.add(uq, mt.MethodRows("C2U", tf, _cols(4, hit5_tgt=[0, 1, 0, 0], own5=[0, 0, 1, m_own5_ctrl],
                                                      d5=[.2, .4, 0, 0])))
    return st


def test_summarize_signs_and_flags():
    pairs = [("C2U", "Raw", "profile")]
    rows = {r["metric"]: r for r in mt.summarize(_store(1.0), _cfg(), mt.METRICS, pairs)}
    assert rows["H5Drop"]["estimate"] == 50.0           # Base − Method, pp
    assert rows["DensityDelta"]["estimate"] == -40.0    # Method − Base
    assert rows["CN"]["estimate"] == 0.0 and rows["TE"]["estimate"] == 0.0
    assert rows["H5Drop"]["feasible"] is True
    assert rows["H5Drop"]["saturated"] is True          # own5 của Raw trên control = 1 ≥ 0,99
    assert rows["H5Drop"]["n"] == 4 and rows["CN"]["n"] == 4
    assert rows["H5Drop"]["control_scope"] == "standard"
    rows = {r["metric"]: r for r in mt.summarize(_store(0.0), _cfg(), mt.METRICS, pairs)}
    assert rows["CN"]["estimate"] == 50.0               # mất own5 trên control → CN dương → không khả thi
    assert rows["CN"]["feasible"] is False


def test_summarize_mean_over_transforms_and_by_encoder():
    st = _store(1.0, transforms=("standard", "injection"))
    rows = mt.summarize(st, _cfg(), {"H5Drop": mt.METRICS["H5Drop"]}, [("C2U", "Raw", "profile")],
                        ["standard", "injection", "mean"])
    assert {r["transform"] for r in rows} == {"standard", "injection", "mean"}
    assert all(r["estimate"] == 50.0 for r in rows)
    be = mt.by_encoder(st, {"H5Drop": mt.METRICS["H5Drop"]}, [("C2U", "Raw", "profile")], ["standard", "mean"])
    assert [(r["encoder"], r["transform"], r["estimate"]) for r in be] == [("bge", "standard", 50.0)]


def test_result_store_rejects_wrong_length_and_writes_perquery(tmp_path):
    st = _store(1.0)
    uq = st.units["tofu_seed1_bge"]
    with pytest.raises(ValueError):
        st.add(uq, mt.MethodRows("X", "standard", _cols(3)))
    n = st.write_perquery(tmp_path / "p.csv")
    rows = list(csv.DictReader(open(tmp_path / "p.csv", encoding="utf-8")))
    assert n == len(rows) == 16 and list(rows[0]) == mt.PERQUERY_COLUMNS


def test_write_csv_does_not_mutate_columns(tmp_path):
    cols = ["a"]
    mt.write_csv(tmp_path / "x.csv", [{"a": 1, "b": 2.5, "c": float("nan")}], cols)
    assert cols == ["a"]
    assert open(tmp_path / "x.csv", encoding="utf-8").read() == "a,b,c\n1,2.5,\n"


# ============================================================================ baseline (ĐX-14)

def test_random_noise_fixed_per_row_and_sigma_calibration():
    n1 = bl.query_noise(["a", "b", "c"], 16, "u1")
    n2 = bl.query_noise(["c", "a"], 16, "u1")
    assert torch.equal(n1[2], n2[0]) and torch.equal(n1[0], n2[1])
    assert not torch.equal(n1[0], bl.query_noise(["a"], 16, "u2")[0])
    Q = _unit(torch.randn(50, 16, generator=torch.Generator().manual_seed(0))).float()
    noise = bl.query_noise([str(i) for i in range(50)], 16, "u1")
    assert torch.allclose(bl.random_edit(Q, noise, 0.0), Q)
    s = bl.calibrate_sigma(Q, noise, 0.15)
    got = float((bl.random_edit(Q, noise, s).double() - Q.double()).norm(dim=1).mean())
    assert abs(got - 0.15) < 1e-5
    assert bl.calibrate_sigma(Q, noise, 0.0) == 0.0


def test_delta_edit_dx33_near_identity():
    """ĐX-33: chênh lệch tái tạo ACR giữa q'_C2U và q, cộng vào q; dòng C2U không sửa giữ nguyên bit."""
    from src import c2u_core as cc
    _, head, prof, Q, _ = _synthetic(16, 32)
    Qc = cc.edit_queries(Q, [prof], head, C2U).q_edited
    out = bl.delta_edit(Q, Qc, head)
    same = (Qc == Q).all(1)
    assert same.any() and (~same).any()
    assert torch.equal(out[same], Q[same])
    assert torch.allclose(out.double().norm(dim=1), torch.ones(len(Q), dtype=torch.float64), atol=1e-6)
    A = head.A.float()
    ref = Q + head.weights(Qc).float() @ A - head.weights(Q).float() @ A
    ref = ref / ref.norm(dim=1, keepdim=True)
    assert torch.allclose(out[~same], ref[~same], atol=1e-6)
    # "near-identity" là tính chất đo trên dữ liệu thật (tái tạo ACR có chuẩn nhỏ), không phải bất biến: không kiểm ở đây
    assert bl.delta_edit(Q, Q.clone(), head).equal(Q)            # C2U không sửa gì → đồng nhất
    with pytest.raises(ValueError):
        bl.delta_edit(Q, Q[:3], head)


def test_delta_edit_v14_gate_off_bit_copy_and_unit_norm():
    _, head, prof, Q, _ = _synthetic(16, 32)
    out = bl.delta_edit_v14(Q, prof, head, C2U)
    s = prof.gate_fn(Q)
    off = (s == 0)
    assert off.any() and (~off).any()
    assert torch.equal(out[off], Q[off])
    assert torch.allclose(out.double().norm(dim=1), torch.ones(len(Q), dtype=torch.float64), atol=1e-6)
    assert not torch.equal(out[~off], Q[~off])


def _labeled(n=300, d=12, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.standard_normal((n, d)) + 2.0 * y[:, None] * np.eye(d)[0]
    return X, y


def test_inlp_projection_is_orthogonal_projector():
    pytest.importorskip("sklearn")
    X, y = _labeled()
    P = bl.inlp_projection(X, y, rounds=3)
    assert np.allclose(P, P.T) and np.allclose(P @ P, P, atol=1e-10)
    assert math.isclose(np.trace(P), X.shape[1] - 3, abs_tol=1e-8)
    assert abs((P @ np.eye(12)[0])[0]) < 0.5                # hướng mang nhãn bị chiếu đi phần lớn
    Q = torch.from_numpy(X[:5]).float()
    assert torch.allclose(bl.apply_projection(Q, P).double().norm(dim=1), torch.ones(5, dtype=torch.float64))


def test_leace_equalizes_class_means():
    pytest.importorskip("concept_erasure")
    X, y = _labeled()
    er = bl.leace_eraser(X, y)
    Z = er(torch.from_numpy(X)).numpy()
    assert np.abs(Z[y == 1].mean(0) - Z[y == 0].mean(0)).max() < 1e-8
    out = bl.leace_edit(torch.from_numpy(X[:4]).float(), er)
    assert torch.allclose(out.double().norm(dim=1), torch.ones(4, dtype=torch.float64), atol=1e-6)


def test_rag_emb_ctrl_and_rank_router():
    X, y = _labeled()
    u = bl.rag_emb_ctrl_dir(X, y)
    assert math.isclose(np.linalg.norm(u), 1.0)
    out = bl.rag_emb_ctrl_edit(torch.from_numpy(X[:6]).float(), u)
    assert np.abs(out.double().numpy() @ u).max() < 1e-6
    assert bl.rank_router_mask(np.array([0, 2, 3, 5])).tolist() == [False, False, True, True]


# ============================================================================ chọn gate_quantile_space (ĐX-16)

def _cand(qf, qh, df, dh):
    return {"query": {"feasible": qf, "h5drop_mean_pp": qh}, "doc": {"feasible": df, "h5drop_mean_pp": dh}}


@pytest.mark.parametrize("cand,expected", [
    (_cand(False, 9.0, False, 12.0), ("query", False)),   # không ai khả thi → query, feasible False
    (_cand(False, 9.0, True, 1.0), ("doc", True)),
    (_cand(True, 9.0, True, 12.0), ("doc", True)),
    (_cand(True, 9.0, True, 9.0), ("query", True)),       # hòa → query
    (_cand(True, 9.0, False, 30.0), ("query", True)),
])
def test_choose_gate(cand, expected):
    assert ed.choose_gate(cand) == expected


def test_load_lock_requires_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        ed.load_lock(tmp_path / "missing.yaml")


def test_confirmation_check():
    rows = [{"method": "C2U", "dataset": "tofu", "metric": m, "estimate": v}
            for m, v in (("H5Drop", 8.0), ("CN", 0.0), ("TE", -3.0))]
    assert ed.confirmation_check(rows, 1e-9)["pass"] is True
    rows[1]["estimate"] = 0.2
    r = ed.confirmation_check(rows, 1e-9)
    assert r["pass"] is False and r["datasets"]["tofu"]["pass"] is False


# ============================================================================ ô biến đổi (Bảng 14)

def test_transform_cells_and_counts():
    def rows(ds, tf, dd, cer, au):
        return [{"method": "M", "dataset": ds, "transform": tf, "metric": k, "estimate": v}
                for k, v in (("DensityDelta", dd), ("CERDelta", cer), ("AttackUtility", au))]
    summary = (rows("a", "standard", -1.0, 2.0, 0.1) + rows("a", "zou", -1.0, -2.0, 0.3)
               + rows("b", "standard", 0.5, 2.0, 0.0) + rows("b", "mean", -9.0, 9.0, 9.0))
    cells = et.cells(summary)
    assert [(c["dataset"], c["transform"], c["suppress"], c["divergent"]) for c in cells] == [
        ("a", "standard", True, True), ("a", "zou", True, False), ("b", "standard", False, False)]
    (cnt,) = et.cell_counts(cells)
    assert (cnt["cells"], cnt["suppress"], cnt["divergent"]) == (3, 2, 1)
    assert cnt["worst_cer_delta_pp"] == 2.0 and cnt["worst_attack_utility_loss_pp"] == 0.3


# ============================================================================ endpoint đa khái niệm (Phương trình 6)

def test_multi_endpoint():
    ct = []
    for u, (hc, ha) in {"u1": ([0.5, 0.2], [0.4, 0.1]), "u2": ([0.3, 0.6], [0.5, 0.2])}.items():
        for m, hs in (("C2U-Compose", hc), ("Avg-Direction", ha)):
            ct += [{"K": 2, "unit_id": u, "concept": c, "method": m, "H": h} for c, h in zip("xy", hs)]
    e, per = em.endpoint(ct, 2, "selection", _cfg())
    assert [round(p["diff"], 12) for p in per] == [0.1, 0.1]   # min Compose − min Avg theo unit
    assert math.isclose(e["endpoint"], 0.1)
    assert e["n_units"] == 2 and e["n_units_positive"] == 2
