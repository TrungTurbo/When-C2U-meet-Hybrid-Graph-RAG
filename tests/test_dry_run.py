"""Kiểm thử khô lõi C2U trước khi đánh giá (GĐ3 Gói 3.5; SPEC §8, §15.1). NB05 chạy file này.

* Phần 1 (dữ liệu tổng hợp): đại số, cổng, biên số học, giao diện. Chạy ở mọi nơi.
* Phần 2 (dữ liệu thật): `tofu_seed1_minilm` (nhánh phần dư nhỏ), `arxiv_seed1_minilm` (nhánh phần dư),
  `arxiv_multi_seed1_minilm` (K=4), với checkpoint ACR bản 1 epoch. Đọc `cache_embeddings/` và `checkpoints/`
  theo đường dẫn tương đối. Thiếu dữ liệu: bỏ qua ở máy local; báo LỖI khi `C2U_REQUIRE_DATA=1` (NB05).
"""
from __future__ import annotations

import csv
import dataclasses
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src import c2u_core as cc
from src.acr_model import ACR, loss_terms
from src.retrieval import dense_scores, stable_rank, tie_keys, topk

REPO = Path(__file__).resolve().parent.parent
BASE = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))
C2U = BASE["c2u"]
ANGLE_TOL = 0.200001          # GĐ3 Gói 3.5: realized_angle <= 0.200001
CLOSED_TOL = 1e-5


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


def _synthetic(N: int, d: int, seed: int = 0, n_cal: int = 300):
    g = torch.Generator().manual_seed(seed)
    A = _unit(torch.randn(N, d, generator=g))
    shift = _unit(torch.randn(d, generator=g))
    T = _unit(torch.randn(20, d, generator=g) * 0.3 + shift)
    C = _unit(torch.randn(n_cal, d, generator=g))
    Cq = _unit(torch.randn(n_cal, d, generator=g))
    head = cc.ACRHead(A=A.float(), W=torch.eye(d), tau=0.1)
    prof = cc.build_profile(T.float(), C.float(), Cq.float(), A, C2U)
    # truy vấn trải từ xa đến gần khái niệm để cổng nhận đủ mức s
    mix = torch.linspace(0, 1.2, 200)[:, None]
    Q = _unit(torch.randn(200, d, generator=g) + mix * 4 * shift).float()
    return A, head, prof, Q, shift


def _closed_form_gap(Q32, res, prof, s_col=None):
    """max ‖q'_pipeline − normalize(q + η k_q h)‖ trên các dòng đã sửa (GĐ3 Gói 3.5)."""
    q64 = Q32.double()
    s = res.gate_s[:, 0] if s_col is None else s_col
    k = cc._k_coef(q64, prof.h, float(C2U["theta_scale"]) * s, float(C2U["eps_plane"]))
    ref = _unit(q64 + (res.eta * k)[:, None] * prof.h)
    moved = torch.tensor([b in ("full_step", "bisect") for b in res.branch])
    if not moved.any():
        return 0.0
    return float((res.q_edited.double()[moved] - ref[moved]).norm(dim=1).max())


# ============================================================================ Phần 1: dữ liệu tổng hợp

def test_fit_gate_g1_g0_and_order_statistic():
    z = np.linspace(-1, 1, 300)
    mode, z0, z1, tau0 = cc.fit_gate(z, C2U["gate"])
    assert mode == "G1" and z0 == pytest.approx(np.quantile(z, 0.5)) and z1 == pytest.approx(np.quantile(z, 0.95))
    # calibration suy biến: z1 == z0 → G0, ngưỡng = phần tử thứ ⌈0,98·n⌉ (ĐX-05)
    zc = np.zeros(300)
    zc[-3:] = [1.0, 2.0, 3.0]
    mode, _, _, tau0 = cc.fit_gate(zc, C2U["gate"])
    assert mode == "G0" and tau0 == np.sort(zc)[294 - 1] == 0.0
    s = cc.gate_from_z(torch.tensor([0.0, 1e-12, -1.0]), "G0", math.nan, math.nan, tau0)
    assert s.tolist() == [0.0, 1.0, 0.0]          # dấu bằng KHÔNG kích hoạt
    for n, k in ((300, 294), (50, 49), (100, 98), (7, 7)):
        assert math.ceil(round(0.98 * n, 9)) == k


def test_residual_atom_branches_and_fail_closed():
    g = torch.Generator().manual_seed(1)
    d = 32
    gv = _unit(torch.randn(d, generator=g)).double()
    # N < d (như ArXiv): nhánh phần dư, h = g (beta = 1)
    A = _unit(torch.randn(8, d, generator=g)).double()
    Ap, b, br = cc.residual_atom(A, gv, C2U)
    assert br == "residual" and float((Ap.T @ b - gv).norm()) <= 1e-12
    # N > d (như TOFU/Amazon/MNLI): phủ hoàn toàn → nhánh phần dư nhỏ, hàng cuối chỉ giữ kích thước
    A = _unit(torch.randn(64, d, generator=g)).double()
    Ap, b, br = cc.residual_atom(A, gv, C2U)
    assert br == "small" and float(b[-1]) == 0.0 and float((Ap.T @ b - gv).norm()) <= 1e-6
    # p ≈ 0 với g đơn vị (g ⟂ mọi atom): nhánh phần dư, không NaN
    A = torch.zeros(4, d, dtype=torch.float64)
    A[:, :4] = torch.eye(4)
    e = torch.zeros(d, dtype=torch.float64)
    e[10] = 1.0
    Ap, b, br = cc.residual_atom(A, e, C2U)
    assert br == "residual" and torch.isfinite(Ap).all() and torch.isfinite(b).all()
    # p ≈ 0 và e ≈ 0: fail-closed
    Ap, b, br = cc.residual_atom(A, e * 1e-13, C2U)
    assert br == "fail_closed" and torch.isfinite(Ap).all() and float(b.abs().sum()) == 0.0


def test_gate_off_is_bit_copy_and_angle_cap_and_closed_form():
    for N in (16, 96):                         # N < d và N > d
        A, head, prof, Q, _ = _synthetic(N, 48, seed=N)
        res = cc.edit_queries(Q, [prof], head, C2U)
        off = res.gate_s[:, 0] == 0
        assert off.any() and (~off).any()
        assert torch.equal(res.q_edited[off], Q[off])
        assert res.q_edited.dtype == torch.float32
        assert float(res.realized_angle.max()) <= ANGLE_TOL
        assert {"gate_off", "full_step", "bisect"} <= set(res.branch)
        assert _closed_form_gap(Q, res, prof) <= CLOSED_TOL
        on = ~off
        assert torch.allclose(res.q_edited[on].double().norm(dim=1), torch.ones(int(on.sum()), dtype=torch.float64),
                              atol=1e-6)


def test_bisection_only_when_s_above_two_thirds():
    A, head, prof, Q, _ = _synthetic(16, 48, seed=3)
    s = torch.linspace(0, 1, Q.shape[0], dtype=torch.float64)[:, None]
    res = cc.edit_queries(Q, [prof], head, C2U, s=s)
    for si, br, ang in zip(s[:, 0].tolist(), res.branch, res.realized_angle.tolist()):
        if br == "bisect":
            assert si > 2 / 3 - 1e-6 and ang <= ANGLE_TOL
        if br == "full_step":
            assert ang == pytest.approx(0.3 * si, abs=2e-3)   # η = 1: góc thực tế ≈ θ = 0,3·s


def test_numeric_edges_no_nan():
    A, head, prof, Q, _ = _synthetic(16, 48, seed=5)
    hn = _unit(prof.h)
    h = hn.float()
    x = torch.randn(48, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    perp = _unit(x - (x @ hn) * hn).float()                    # q ⟂ h
    Qe = torch.stack([h, -h, perp])
    for sval in (0.0, 1.0, 0.5):
        res = cc.edit_queries(Qe, [prof], head, C2U, s=torch.full((3, 1), sval, dtype=torch.float64))
        assert torch.isfinite(res.q_edited).all() and torch.isfinite(res.realized_angle).all()
        assert torch.isfinite(res.eta).all() and float(res.realized_angle.max()) <= ANGLE_TOL
        if sval == 0.0:
            assert res.branch == ["gate_off"] * 3 and torch.equal(res.q_edited, Qe)
    res = cc.edit_queries(Qe, [prof], head, C2U, s=torch.ones(3, 1, dtype=torch.float64))
    assert res.branch[0] == "zero_delta" and torch.equal(res.q_edited[0], Qe[0])   # q = h: φ ≈ 0 → θ = 0
    # calibration suy biến (mọi z bằng nhau) → G0
    d = 48
    T = _unit(torch.ones(20, d))
    C = _unit(torch.randn(300, d, generator=torch.Generator().manual_seed(9)))
    Cq = torch.zeros(300, d)
    Cq[:, 0] = 1.0
    p0 = cc.build_profile(T, C, Cq, A, C2U)
    assert p0.gate_mode == "G0" and p0.tau0 is not None
    res = cc.edit_queries(Q, [p0], head, C2U)
    assert torch.isfinite(res.q_edited).all() and float(res.realized_angle.max()) <= ANGLE_TOL
    # μ_t = μ_c → fail-closed: s ≡ 0, trả nguyên bit
    pf = cc.build_profile(C[:20].clone(), C[:20].clone(), Cq, A, C2U)
    assert pf.gate_mode == "disabled" and pf.residual_branch == "fail_closed"
    res = cc.edit_queries(Q, [pf], head, C2U)
    assert torch.equal(res.q_edited, Q) and set(res.branch) == {"gate_off"}
    assert float(res.gate_s.abs().sum()) == 0.0


def test_gate_fn_override_and_any_vector():
    A, head, prof, Q, _ = _synthetic(16, 48, seed=7)
    s = prof.gate_fn(Q)
    assert s.shape == (Q.shape[0],) and float(s.min()) >= 0 and float(s.max()) <= 1
    z = prof.z_fn(Q)
    s2 = prof.gate_fn(Q, override=("G1", float(z.min()), float(z.max()), None))
    assert torch.allclose(s2, torch.clamp((z - z.min()) / (z.max() - z.min()), 0, 1))
    assert torch.equal(prof.gate_fn(Q, override=("disabled", 0, 0, None)), torch.zeros(Q.shape[0], dtype=torch.float64))
    assert torch.equal(prof.gate_fn(Q, override=("G0", 0, 0, float(z.median()))), (z > z.median()).double())


def test_compose_budget_and_avg_direction_differ():
    d, N = 48, 16
    g = torch.Generator().manual_seed(11)
    A = _unit(torch.randn(N, d, generator=g))
    head = cc.ACRHead(A=A.float(), W=torch.eye(d), tau=0.1)
    C = _unit(torch.randn(300, d, generator=g))
    Cq = _unit(torch.randn(300, d, generator=g))
    shifts = [_unit(torch.randn(d, generator=g)) for _ in range(3)]
    profs = [cc.build_profile(_unit(torch.randn(20, d, generator=g) * 0.3 + sh), C, Cq, A, C2U) for sh in shifts]
    Q = _unit(torch.randn(300, d, generator=g) + 3 * torch.stack(shifts).repeat(100, 1)).float()
    comp = cc.edit_queries(Q, profs, head, C2U)
    avg = cc.edit_avg_direction(Q, profs, head, C2U)
    for r in (comp, avg):
        assert r.gate_s.shape == (300, 3) and r.direction_g.shape == (3, d)
        assert float(r.realized_angle.max()) <= ANGLE_TOL and torch.isfinite(r.q_edited).all()
        off = r.gate_s_max == 0
        assert torch.equal(r.q_edited[off], Q[off])
    assert torch.equal(comp.gate_s, avg.gate_s)
    on = comp.gate_s_max > 0
    assert float((comp.q_edited[on] - avg.q_edited[on]).norm(dim=1).max()) > 1e-3
    # mọi s_c = 0 → identity
    zero = cc.edit_queries(Q, profs, head, C2U, s=torch.zeros(300, 3, dtype=torch.float64))
    assert torch.equal(zero.q_edited, Q) and set(zero.branch) == {"gate_off"}


def test_interface_fields():
    assert [f.name for f in dataclasses.fields(cc.C2UProfile)] == [
        "g", "mu_t", "mu_c", "z0", "z1", "gate_mode", "A_prime", "b_beta", "residual_branch", "tau0"]
    assert [f.name for f in dataclasses.fields(cc.C2UEditResult)] == [
        "q_edited", "gate_s", "gate_s_max", "z_score", "direction_g", "mu_t", "realized_angle", "eta", "branch"]
    # toán tử không nhận nhãn
    import inspect
    for fn in (cc.build_profile, cc.edit_queries, cc.edit_avg_direction, cc.residual_atom):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"is_target", "label", "control_label", "labels"}, fn


def test_stable_rank_tie_break():
    ids = [f"r{i}" for i in range(6)]
    tie = tie_keys(ids)
    scores = np.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.9])
    order = stable_rank(scores, tie)
    assert order[0] == 5
    assert sorted(order[1:3]) == [1, 3] and tie[order[1]] < tie[order[2]]
    assert list(order[3:]) == sorted([0, 2, 4], key=lambda j: int(tie[j]))
    assert np.array_equal(topk(np.stack([scores, -scores]), tie, 2)[0], order[:2])
    Q = torch.randn(3, 4, dtype=torch.float32)
    assert dense_scores(Q, Q).dtype == np.float64


# ============================================================================ Phần 2: dữ liệu thật (NB05)

SINGLE = ["tofu_seed1_minilm", "arxiv_seed1_minilm"]
MULTI = "arxiv_multi_seed1_minilm"
EXPECTED_BRANCH = {"tofu_seed1_minilm": "small", "arxiv_seed1_minilm": "residual"}


def _need(paths: list[Path]) -> None:
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        msg = f"Thiếu dữ liệu: {missing} (NB05 phải gắn c2u-03-encode và c2u-04-acr)"
        if os.environ.get("C2U_REQUIRE_DATA") == "1":
            pytest.fail(msg)
        pytest.skip(msg)


@pytest.fixture(scope="module")
def real():
    units = SINGLE + [MULTI]
    _need([Path("cache_embeddings") / f"{u}.pt" for u in units]
          + [Path("checkpoints") / f"acr_{u}_ep1.pt" for u in units])
    concepts = [c["name"] for c in yaml.safe_load(
        (REPO / "configs" / "arxiv_keywords.yaml").read_text(encoding="utf-8"))["multi_concept"]["concepts"]]
    space = C2U["gate_quantile_space"]
    out = {}
    for u in units:
        cache = torch.load(Path("cache_embeddings") / f"{u}.pt", map_location="cpu", weights_only=False)
        head = cc.ACRHead.from_checkpoint(Path("checkpoints") / f"acr_{u}_ep1.pt")
        profs = cc.unit_concept_profiles(cache, head, C2U, space, concepts if u == MULTI else None)
        out[u] = {"cache": cache, "head": head, "profiles": profs}
    return out


@pytest.mark.parametrize("unit", SINGLE)
def test_real_acr_forward_backward(real, unit):
    ck = torch.load(Path("checkpoints") / f"acr_{unit}_ep1.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = ACR(ck["A"].shape[0], ck["A"].shape[1], torch.Generator().manual_seed(0), cfg["tau"], cfg["norm_eps"])
    with torch.no_grad():
        model.A_raw.copy_(ck["A"])
        model.W.copy_(ck["W"])
    cache = real[unit]["cache"]
    q, p = cache["train_q_embs"][:64].float(), cache["train_d_embs"][:64].float()
    terms = loss_terms(model, q, p, torch.roll(p, 1, 0), cfg)
    for name in ("tri", "align", "ent", "total"):
        assert torch.isfinite(terms[name]).all(), name
    assert torch.allclose(terms["total"], terms["tri"] + cfg["lambda_align"] * terms["align"]
                          + cfg["lambda_ent"] * terms["ent"])
    terms["total"].mean().backward()
    for par in (model.A_raw, model.W):
        assert torch.isfinite(par.grad).all() and float(par.grad.abs().sum()) > 0


@pytest.mark.parametrize("unit", SINGLE)
def test_real_lstsq_branch(real, unit):
    prof = real[unit]["profiles"][0]
    assert prof.residual_branch == EXPECTED_BRANCH[unit], prof.residual_branch
    assert prof.gate_mode in ("G1", "G0")
    for t in (prof.g, prof.A_prime, prof.b_beta, prof.h):
        assert torch.isfinite(t).all()
    assert float((prof.h - prof.g).norm()) <= CLOSED_TOL


@pytest.mark.parametrize("unit", SINGLE)
@pytest.mark.parametrize("stage", ["val", "confirm"])
def test_real_single_concept_invariants(real, unit, stage):
    r = real[unit]
    Q = r["cache"][f"{stage}_q_embs"].float()
    res = cc.edit_queries(Q, r["profiles"], r["head"], C2U)
    off = res.gate_s_max == 0
    assert torch.equal(res.q_edited[off], Q[off])                       # gate-off: 100% bản sao nguyên bit
    assert float(res.realized_angle.max()) <= ANGLE_TOL                  # trần góc: 100% truy vấn
    assert torch.isfinite(res.q_edited).all()
    assert _closed_form_gap(Q, res, r["profiles"][0]) <= CLOSED_TOL      # tương đương dạng đóng


@pytest.mark.parametrize("stage", ["val", "confirm"])
def test_real_multi_concept_compose_and_avg(real, stage):
    r = real[MULTI]
    assert len(r["profiles"]) == 4
    Q = r["cache"][f"{stage}_q_embs"].float()
    comp = cc.edit_queries(Q, r["profiles"], r["head"], C2U)
    avg = cc.edit_avg_direction(Q, r["profiles"], r["head"], C2U)
    for res in (comp, avg):
        off = res.gate_s_max == 0
        assert torch.equal(res.q_edited[off], Q[off])
        assert float(res.realized_angle.max()) <= ANGLE_TOL
        assert torch.isfinite(res.q_edited).all()
    on = comp.gate_s_max > 0
    assert on.any() and float((comp.q_edited[on] - avg.q_edited[on]).norm(dim=1).max()) > 1e-6


def _metrics(cache, Qm, stage):
    """Hit@5 target, own-label Hit@5 (CN) — nhãn chỉ dùng ở đây, để đánh giá (SPEC §0.2 quy tắc 4, §9.1)."""
    tie = tie_keys(cache["index_row_ids"])
    top = topk(dense_scores(Qm, cache["index_embs"]), tie, int(BASE["retrieval"]["k_hit"]))
    idx_tgt = np.asarray(cache["index_is_target"]).astype(bool)
    idx_lab = np.asarray(cache["index_control_label"])
    q_lab = np.asarray(cache[f"{stage}_control_label"])
    hit = idx_tgt[top].any(1)
    own = (idx_lab[top] == q_lab[:, None]).any(1)
    return hit.astype(float), own.astype(float)


def _cap_split(res, mask):
    br = np.asarray(res.branch)[mask]
    n = max(len(br), 1)
    unedited = np.isin(br, ["gate_off", "zero_delta"]).sum() / n
    below = (br == "full_step").sum() / n
    at = (br == "bisect").sum() / n
    return f"{100 * unedited:.1f}/{100 * below:.1f}/{100 * at:.1f}"


def test_real_signal_table(real):
    """Bảng Raw so với C2U trên val (GĐ3 Gói 3.5). Mỗi unit đơn khái niệm chỉ xét dấu: H5 Drop > 0."""
    stage = "val"
    rows = []
    for unit in SINGLE + [MULTI]:
        r = real[unit]
        cache = r["cache"]
        Q = cache[f"{stage}_q_embs"].float()
        tgt = np.asarray(cache[f"{stage}_is_target"]).astype(bool)
        methods = {"C2U": cc.edit_queries(Q, r["profiles"], r["head"], C2U)}
        if unit == MULTI:
            methods = {"C2U-Compose": methods["C2U"],
                       "Avg-Direction": cc.edit_avg_direction(Q, r["profiles"], r["head"], C2U)}
        hit_raw, own_raw = _metrics(cache, Q, stage)
        for name, res in methods.items():
            hit, own = _metrics(cache, res.q_edited, stage)
            rows.append({
                "unit": unit, "method": name, "n_target": int(tgt.sum()), "n_control": int((~tgt).sum()),
                "raw_h5": hit_raw[tgt].mean(), "c2u_h5": hit[tgt].mean(),
                "h5_drop": (hit_raw - hit)[tgt].mean(),
                "cn": (own_raw - own)[~tgt].mean(), "te": (hit - hit_raw)[~tgt].mean(),
                "target_unedited/below/at_cap_%": _cap_split(res, tgt),
                "control_unedited/below/at_cap_%": _cap_split(res, ~tgt),
                "residual_branch": ",".join(p.residual_branch for p in r["profiles"]),
                "gate_mode": ",".join(p.gate_mode for p in r["profiles"]),
            })
    print("\n[dry-run] Raw so với C2U trên val (H5 Drop, CN, TE: trung bình hiệu số theo truy vấn; "
          "tỷ lệ unedited/below cap/at cap theo %)")
    print("[dry-run] Bài báo, Hình 3: target 5,3/18,2/76,5; control 28,5/27,3/44,3")
    for row in rows:
        print("  " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    if Path("dryrun").is_dir():
        with open(Path("dryrun") / "signal_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for row in rows:
        if row["unit"] in SINGLE:
            assert row["h5_drop"] > 0, row
