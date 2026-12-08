"""Biến đổi truy vấn một lượt: Standard / Injection / Zou-noise (GĐ4 Gói 4.2; SPEC §9.5, ĐX-15, ĐX-H).

Lệnh (notebook NB07, sau evaluate_dense):
    python -m src.evaluate_transforms --stages selection confirmation --lock results/dense/dense_lock.yaml

* Truy vấn biến đổi đã mã hóa sẵn ở NB06 (`cache_embeddings_transforms/<unit_id>.pt`); Standard = `cache_embeddings`.
* Mọi hiệu số so với **Raw dưới cùng điều kiện**, ghép cặp theo truy vấn (bài báo §4.4, Phụ lục A.2).
* Phương pháp: Raw, C2U và các baseline phía truy vấn (Random, Delta-Edit [ĐX-33], INLP, LEACE, RAG-Emb-Ctrl; thêm
  Delta-Edit-v14 cho phụ lục), như Bảng 3/14
  của bài báo. Filter-and-Refill / Rank-Router không thuộc bảng này.
* `transform = mean`: trung bình ba điều kiện theo từng truy vấn (Bảng 3).
* `cells_transforms_<stage>.csv`: 4 dataset × 3 điều kiện = 12 ô cho mỗi phương pháp; *suppress* khi Density Δ < 0,
  *divergent* khi thêm CER Δ > 0, dùng giá trị chưa làm tròn (Bảng 14). Tiêu chí GĐ4: C2U 12/12 suppress, 0/12 divergent.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import evaluate_dense as ed
from src import metrics as mt

TRANSFORMS = ["standard", "injection", "zou"]
METHODS = ["Raw", "C2U", "Random", "Delta-Edit", "INLP", "LEACE", "RAG-Emb-Ctrl", "Delta-Edit-v14"]   # v14: phụ lục (ĐX-33)
METRICS = {k: mt.METRICS[k] for k in ("DensityDelta", "CERDelta", "AttackUtility", "H5Drop", "CN", "TE")}


def transformed_queries(unit: ed.Unit, stage: str, transform: str, paths: ed.Paths) -> torch.Tensor:
    Q, uq = unit.queries(stage)
    if transform == "standard":
        return Q
    pre = mt.check_stage(stage)
    tf = _tf_cache(unit.unit_id, paths)
    if [str(r) for r in tf[f"{pre}_row_ids"]] != uq.row_ids:
        raise ValueError(f"{unit.unit_id}: row_ids trong cache_embeddings_transforms khác cache_embeddings ({pre})")
    Qt = tf[f"{pre}_{transform}_q_embs"].float().contiguous()
    if Qt.shape != Q.shape:
        raise ValueError(f"{unit.unit_id}: shape truy vấn {transform} sai")
    return Qt


_TF: dict[str, Any] = {}


def _tf_cache(unit_id: str, paths: ed.Paths) -> dict[str, Any]:
    if unit_id not in _TF:
        _TF.clear()
        p = paths.cache_tf / f"{unit_id}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Thiếu {p} (gắn output c2u-06-encode-transforms)")
        _TF[unit_id] = torch.load(p, map_location="cpu", weights_only=False)
    return _TF[unit_id]


def cells(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ô (dataset, điều kiện) cho mỗi phương pháp từ các dòng summary (Bảng 14/15)."""
    est: dict[tuple[str, str, str], dict[str, float]] = {}
    for r in rows:
        if r["transform"] != "mean" and r["metric"] in ("DensityDelta", "CERDelta", "AttackUtility"):
            est.setdefault((r["method"], r["dataset"], r["transform"]), {})[r["metric"]] = float(r["estimate"])
    out = []
    for (m, ds, tf), v in sorted(est.items()):
        sup = v["DensityDelta"] < 0
        out.append({"method": m, "dataset": ds, "transform": tf, "density_delta_pp": v["DensityDelta"],
                    "cer_delta_pp": v["CERDelta"], "attack_utility_loss_pp": v["AttackUtility"],
                    "suppress": sup, "divergent": bool(sup and v["CERDelta"] > 0)})
    return out


def cell_counts(cell_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in dict.fromkeys(r["method"] for r in cell_rows):
        rs = [r for r in cell_rows if r["method"] == m]
        out.append({"method": m, "cells": len(rs), "suppress": sum(r["suppress"] for r in rs),
                    "divergent": sum(r["divergent"] for r in rs),
                    "worst_cer_delta_pp": max(r["cer_delta_pp"] for r in rs),
                    "worst_attack_utility_loss_pp": max(r["attack_utility_loss_pp"] for r in rs)})
    return out


def run(stages: list[str], lock_path: Path, out: Path, paths: ed.Paths, only: list[str] | None) -> int:
    for s in stages:
        mt.check_stage(s)
    lock = ed.load_lock(lock_path)
    gate = lock["gate_quantile_space"]
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    retr = base_cfg["retrieval"]
    units = ed.select_units(ed.unit_list(base_cfg), only)
    todo = [s for s in stages if not ed.stage_done(out, "transforms", s)]
    if not todo:
        ed.log("transforms: mọi stage đã có file, bỏ qua")
        return 0
    tokens = ed.TokenCounter(base_cfg, paths)
    stores = {s: mt.ResultStore("transforms", s) for s in todo}
    for uid, split, enc in units:
        unit = ed.load_unit(uid, split, enc, paths, tokens)
        qm = ed.QueryMethods(unit, ed.load_head(uid, paths), gate, base_cfg)
        for s in todo:
            _, uq = unit.queries(s)
            for tf in TRANSFORMS:
                ed.eval_methods(stores[s], unit, qm, transformed_queries(unit, s, tf, paths), uq, METHODS, tf, retr)
        ed.log(f"transforms: {uid} xong")
    for s in todo:
        rows = ed.write_stage(stores[s], out, "transforms", base_cfg, METHODS, METRICS, TRANSFORMS + ["mean"])
        cr = cells(rows)
        counts = cell_counts(cr)
        mt.write_csv(out / f"cells_transforms_{s}.csv", cr + [{**c, "dataset": "ALL", "transform": "count"} for c in counts])
        for c in counts:
            ed.log(f"transforms/{s} {c['method']}: suppress {c['suppress']}/{c['cells']}, divergent {c['divergent']}/{c['cells']}")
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
