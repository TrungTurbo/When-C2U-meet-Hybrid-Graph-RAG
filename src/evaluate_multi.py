"""Đa khái niệm ArXiv: C2U-Compose so với Avg-Direction (GĐ4 Gói 4.3; SPEC §8.5, §9.6).

Lệnh (notebook NB07, sau evaluate_dense):
    python -m src.evaluate_multi --stages selection confirmation --lock results/dense/dense_lock.yaml

* 12 unit `arxiv_multi_seed{1,2,3}_<encoder>`; khái niệm theo thứ tự `configs/arxiv_keywords.yaml` → `multi_concept`.
* Endpoint (Phương trình 6, dạng tỷ lệ như bài báo):
  E = (1/12) Σ_u [min_c H^compose_{u,c} − min_c H^avg_{u,c}], với H_{u,c} = trung bình trên truy vấn target của khái
  niệm c của (hit5_concept[Raw] − hit5_concept[M]); CI từ 4.000 bootstrap trên 12 hiệu số theo unit.
* K=2 chạy làm đối chứng (plan GĐ4 Gói 4.3): hai khái niệm **đầu** theo thứ tự config ("K = 2 is the prefix", bài báo
  Phụ lục); chỉ đánh giá truy vấn target của hai khái niệm đó cùng toàn bộ truy vấn control. Theo bài báo, K=2
  không đạt selection.
* Đầu ra: `perquery_multi_<stage>.csv`, `summary_multi_<stage>.csv` (K=4), `perquery_multiK2_<stage>.csv`,
  `summary_multiK2_<stage>.csv`, `concepts_multi_<stage>.csv` (H_{u,c}), `endpoint_multi_<stage>.csv`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import c2u_core as cc
from src import evaluate_dense as ed
from src import metrics as mt

METHODS = ["Raw", "C2U-Compose", "Avg-Direction"]
METRICS = {**{k: mt.METRICS[k] for k in ("H5Drop", "TC", "CN", "TE")}, **mt.CONCEPT_METRIC}


def concept_names(paths: ed.Paths) -> list[str]:
    cfg = ed.load_yaml(paths.configs / "arxiv_keywords.yaml")
    return [c["name"] for c in cfg["multi_concept"]["concepts"]]


def subset(Q: torch.Tensor, uq: mt.UnitQueries, keep: np.ndarray) -> tuple[torch.Tensor, mt.UnitQueries]:
    idx = np.flatnonzero(keep)
    return Q[torch.from_numpy(idx)], mt.UnitQueries(
        unit_id=uq.unit_id, dataset=uq.dataset, encoder=uq.encoder, seed=uq.seed,
        row_ids=[uq.row_ids[i] for i in idx], role=uq.role[idx], clab=uq.clab[idx],
        concept=None if uq.concept is None else uq.concept[idx])


def eval_unit(store: mt.ResultStore, unit: ed.Unit, head: cc.ACRHead, profiles: list[cc.C2UProfile],
              Q: torch.Tensor, uq: mt.UnitQueries, base_cfg: dict) -> None:
    retr, cfg = base_cfg["retrieval"], base_cfg["c2u"]
    zeros = np.zeros(len(uq.row_ids))
    store.add(uq, mt.MethodRows("Raw", "standard", mt.query_metrics(unit.ix, Q, uq.clab, retr, uq.concept), angle=zeros))
    for name, res in (("C2U-Compose", cc.edit_queries(Q, profiles, head, cfg)),
                      ("Avg-Direction", cc.edit_avg_direction(Q, profiles, head, cfg))):
        cols = mt.query_metrics(unit.ix, res.q_edited, uq.clab, retr, uq.concept)
        store.add(uq, mt.MethodRows(name, "standard", cols, gate_s=res.gate_s_max.numpy(), branch=res.branch,
                                    angle=res.realized_angle.numpy()))


def concept_table(store: mt.ResultStore, concepts: list[str], K: int) -> list[dict[str, Any]]:
    rows = []
    for uid in sorted(store.units):
        uq = store.units[uid]
        raw = store.rows[(uid, "Raw", "standard")].cols["hit5_concept"]
        for m in ("C2U-Compose", "Avg-Direction"):
            mc = store.rows[(uid, m, "standard")].cols["hit5_concept"]
            for c in concepts:
                sel = (uq.role == "target") & (uq.concept == c)
                rows.append({"K": K, "unit_id": uid, "encoder": uq.encoder, "seed": uq.seed, "concept": c, "method": m,
                             "H": float((raw - mc)[sel].mean()), "n": int(sel.sum())})
    return rows


def endpoint(concept_rows: list[dict[str, Any]], K: int, stage: str, base_cfg: dict) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    units = sorted({r["unit_id"] for r in concept_rows})
    per_unit = []
    for u in units:
        mins = {m: min(r["H"] for r in concept_rows if r["unit_id"] == u and r["method"] == m)
                for m in ("C2U-Compose", "Avg-Direction")}
        per_unit.append({"K": K, "unit_id": u, "min_H_compose": mins["C2U-Compose"],
                         "min_H_avg": mins["Avg-Direction"], "diff": mins["C2U-Compose"] - mins["Avg-Direction"]})
    diffs = np.array([r["diff"] for r in per_unit])
    boot = base_cfg["bootstrap"]
    r = mt.bootstrap_mean(diffs, int(boot["B"]), mt.boot_seed(f"arxiv_multi_K{K}", stage,
                                                              "C2U-Compose-vs-Avg-Direction", "endpoint"), boot["ci"])
    summary = {"K": K, "stage": stage, "endpoint": r["estimate"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
               "p_one_sided": r["p_one_sided"], "n_units": len(units), "n_units_positive": int((diffs > 0).sum())}
    return summary, per_unit


def run(stages: list[str], lock_path: Path, out: Path, paths: ed.Paths, only: list[str] | None) -> int:
    for s in stages:
        mt.check_stage(s)
    gate = ed.load_lock(lock_path)["gate_quantile_space"]
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    units = ed.select_units(ed.unit_list(base_cfg, multi=True), only)
    concepts = concept_names(paths)
    designs = {4: concepts, 2: concepts[:2]}
    todo = [s for s in stages if not (ed.stage_done(out, "multi", s) and ed.stage_done(out, "multiK2", s)
                                      and (out / f"endpoint_multi_{s}.csv").exists())]
    if not todo:
        ed.log("multi: mọi stage đã có file, bỏ qua")
        return 0
    tokens = ed.TokenCounter(base_cfg, paths)
    stores = {(s, K): mt.ResultStore("multi" if K == 4 else "multiK2", s) for s in todo for K in designs}
    for uid, split, enc in units:
        unit = ed.load_unit(uid, split, enc, paths, tokens)
        head = ed.load_head(uid, paths)
        for K, cs in designs.items():
            profiles = cc.unit_concept_profiles(unit.cache, head, base_cfg["c2u"], gate, cs)
            for s in todo:
                Q, uq = unit.queries(s, concept=True)
                keep = (uq.role == "control") | np.isin(uq.concept, cs)
                Qk, uqk = subset(Q, uq, keep)
                eval_unit(stores[(s, K)], unit, head, profiles, Qk, uqk, base_cfg)
        ed.log(f"multi: {uid} xong")
    for s in todo:
        ends, all_concepts, all_units = [], [], []
        for K, cs in designs.items():
            st = stores[(s, K)]
            ed.write_stage(st, out, st.phase, base_cfg, METHODS, METRICS)
            ct = concept_table(st, cs, K)
            e, pu = endpoint(ct, K, s, base_cfg)
            ends.append(e)
            all_concepts += ct
            all_units += pu
            ed.log(f"multi/{s} K={K}: endpoint {e['endpoint']:+.5f} CI [{e['ci_lo']:+.5f}, {e['ci_hi']:+.5f}], "
                   f"{e['n_units_positive']}/{e['n_units']} unit dương")
        mt.write_csv(out / f"concepts_multi_{s}.csv", all_concepts)
        mt.write_csv(out / f"endpoint_units_multi_{s}.csv", all_units)
        mt.write_csv(out / f"endpoint_multi_{s}.csv", ends)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stages", nargs="+", required=True)
    p.add_argument("--lock", required=True)
    ed.parse_common(p)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    return run(a.stages, Path(a.lock), Path(a.out), ed.paths_from(a), a.units)


if __name__ == "__main__":
    sys.exit(main())
