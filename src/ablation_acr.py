"""Ablation vai trò ACR (GĐ4 Gói 4.4; SPEC §9.6 [PLAN] + biến thể 1 epoch [ĐX-17]).

Lệnh (notebook NB07, sau evaluate_dense):
    python -m src.ablation_acr --stage selection --lock results/dense/dense_lock.yaml [--with-ep1]

Biến thể (48 unit đơn khái niệm, chỉ selection):
* `C2U` — ACR đã huấn luyện (checkpoint chính `acr_<unit>.pt`, ĐX-09);
* `C2U-ACR-untrained` — ACR chưa huấn luyện: A = normalize(A_raw) với A_raw ~ N(0, 1) **đúng trạng thái khởi tạo
  của lần huấn luyện** (`derive_seed(k, dataset, encoder, "acr_init")`, ĐX-08), W = I;
* `C2U-closed-form` — dạng đóng q' = normalize(q + η k_q g): k_q tính với g thay cho h, η theo cùng vùng tin cậy;
* `C2U-ACR-ep1` (khi `--with-ep1`, ĐX-17) — checkpoint `acr_<unit>_ep1.pt`.

Cổng chỉ phụ thuộc μ_t, μ_c và `gate_quantile_space` (không phụ thuộc A) nên mọi biến thể có cùng cổng.
Đầu ra: `perquery_ablation_selection.csv`, `summary_ablation_selection.csv` (base Raw, và base C2U để thấy mức
chênh giữa các biến thể), `by_encoder_ablation_selection.csv`, `divergence_ablation_selection.csv`
(‖q'_biến thể − q'_C2U‖ theo unit).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from src import c2u_core as cc
from src import evaluate_dense as ed
from src import metrics as mt
from src.acr_dataset import torch_gen
from src.acr_model import ACR

METRICS = {k: mt.METRICS[k] for k in ("H5Drop", "TC", "CN", "TE")}


def untrained_head(unit: ed.Unit, trained: cc.ACRHead, acr_cfg: dict) -> cc.ACRHead:
    n, d = trained.A.shape
    model = ACR(n, d, torch_gen(unit.k, unit.dataset, unit.encoder, "acr_init"), acr_cfg["tau"], acr_cfg["norm_eps"])
    with torch.no_grad():
        A = model.atoms().detach().clone().float().contiguous()
    return cc.ACRHead(A=A, W=torch.eye(d, dtype=torch.float32), tau=float(acr_cfg["tau"]))


def closed_form(Q32: torch.Tensor, prof: cc.C2UProfile, c2u_cfg: dict) -> cc.C2UEditResult:
    """q' = l2n(q + η k_q g), θ = 0,3·s, cùng vùng tin cậy và cùng bất biến gate-off như C2U."""
    Q32 = Q32.detach().cpu().float().contiguous()
    q64 = Q32.double()
    s = prof.gate_fn(Q32)
    if prof.residual_branch == cc.FAIL_CLOSED:
        k = torch.zeros_like(s)
    else:
        k = cc._k_coef(q64, prof.g, float(c2u_cfg["theta_scale"]) * s, float(c2u_cfg["eps_plane"]))
    delta = k[:, None] * prof.g[None]
    on = s > 0
    moved = on & (delta.abs().sum(1) > 0)
    eta, bis = cc._trust_region(q64, delta, cc.c_min(c2u_cfg), int(c2u_cfg["bisection_iters"]))
    eta = torch.where(moved, eta, torch.zeros_like(eta))
    out = Q32.clone()
    new = (q64 + eta[:, None] * delta)
    new = (new / new.norm(dim=1, keepdim=True)).float()
    out[moved] = new[moved]
    cosang = (out.double() * q64).sum(1) / (out.double().norm(dim=1) * q64.norm(dim=1))
    angle = torch.where(moved, torch.arccos(torch.clamp(cosang, -1.0, 1.0)), torch.zeros_like(cosang))
    branch = ["gate_off" if not on[i] else "zero_delta" if not moved[i] else "bisect" if bis[i] else "full_step"
              for i in range(Q32.shape[0])]
    return cc.C2UEditResult(q_edited=out, gate_s=s[:, None], gate_s_max=s, z_score=prof.z_fn(Q32)[:, None],
                            direction_g=prof.g[None], mu_t=prof.mu_t[None], realized_angle=angle, eta=eta, branch=branch)


def run(stage: str, lock_path: Path, out: Path, paths: ed.Paths, only: list[str] | None, with_ep1: bool) -> int:
    mt.check_stage(stage)
    gate = ed.load_lock(lock_path)["gate_quantile_space"]
    if ed.stage_done(out, "ablation", stage):
        ed.log(f"ablation/{stage}: đã có file, bỏ qua")
        return 0
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    retr, cfg = base_cfg["retrieval"], base_cfg["c2u"]
    variants = ["C2U", "C2U-ACR-untrained", "C2U-closed-form"] + (["C2U-ACR-ep1"] if with_ep1 else [])
    units = ed.select_units(ed.unit_list(base_cfg), only)
    tokens = ed.TokenCounter(base_cfg, paths)
    store = mt.ResultStore("ablation", stage)
    div = []
    for uid, split, enc in units:
        unit = ed.load_unit(uid, split, enc, paths, tokens)
        trained = ed.load_head(uid, paths)
        Q, uq = unit.queries(stage)
        zeros = np.zeros(len(uq.row_ids))
        store.add(uq, mt.MethodRows("Raw", "standard", mt.query_metrics(unit.ix, Q, uq.clab, retr), angle=zeros))
        edited = {}
        for v in variants:
            if v == "C2U-closed-form":
                prof = cc.unit_concept_profiles(unit.cache, trained, cfg, gate)[0]
                res = closed_form(Q, prof, cfg)
            else:
                head = {"C2U": trained, "C2U-ACR-untrained": untrained_head(unit, trained, base_cfg["acr"]),
                        "C2U-ACR-ep1": ed.load_head(uid, paths, "ep1") if with_ep1 else None}[v]
                prof = cc.unit_concept_profiles(unit.cache, head, cfg, gate)[0]
                res = cc.edit_queries(Q, [prof], head, cfg)
            edited[v] = res.q_edited
            store.add(uq, mt.MethodRows(v, "standard", mt.query_metrics(unit.ix, res.q_edited, uq.clab, retr),
                                        gate_s=res.gate_s[:, 0].numpy(), branch=res.branch,
                                        angle=res.realized_angle.numpy()))
            if v != "C2U":
                dn = (res.q_edited.double() - edited["C2U"].double()).norm(dim=1)
                div.append({"unit_id": uid, "dataset": unit.dataset, "encoder": enc, "seed": unit.k, "variant": v,
                            "mean_dist_to_C2U": float(dn.mean()), "max_dist_to_C2U": float(dn.max()),
                            "frac_identical": float((dn == 0).double().mean()),
                            "residual_branch": prof.residual_branch})
        ed.log(f"ablation: {uid} xong")
    pairs = [(v, "Raw", "profile") for v in variants] + [(v, "C2U", "profile") for v in variants if v != "C2U"]
    rows = mt.summarize(store, base_cfg, METRICS, pairs)
    mt.write_csv(out / f"by_encoder_ablation_{stage}.csv", mt.by_encoder(store, METRICS, pairs))
    mt.write_csv(out / f"divergence_ablation_{stage}.csv", div)
    store.write_perquery(out / f"perquery_ablation_{stage}.csv")
    mt.write_csv(out / f"summary_ablation_{stage}.csv", rows, mt.SUMMARY_COLUMNS)
    for r in rows:
        if r["metric"] == "H5Drop":
            ed.log(f"ablation/{stage} {r['dataset']:6s} {r['method']:18s} vs {r['base_method']:4s}: "
                   f"H5Drop {r['estimate']:+.3f} pp [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", required=True)
    p.add_argument("--lock", required=True)
    p.add_argument("--with-ep1", action="store_true", help="thêm biến thể ACR 1 epoch (ĐX-17)")
    ed.parse_common(p)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    return run(a.stage, Path(a.lock), Path(a.out), ed.paths_from(a), a.units, a.with_ep1)


if __name__ == "__main__":
    sys.exit(main())
