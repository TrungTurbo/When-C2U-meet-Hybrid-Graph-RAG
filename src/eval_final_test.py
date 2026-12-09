"""Test cuối một lần ở mức truy xuất (GĐ6 Gói 6.1; SPEC §0.2 quy tắc 5, §18.6).

Lệnh (notebook NB12):
    python -m src.eval_final_test --stage test            # chính thức, sau tag prereg-test
    python -m src.eval_final_test --stage confirmation    # DEV_RUN: thử pipeline, không chạm test

Chạy lại đúng các module GĐ4–GĐ5 với ba lock đã commit, không quét lại gì:
* `dense`: Raw, C2U, baseline P1–P2 (`src.evaluate_dense`);
* `transforms`: Standard / Injection / Zou-noise (`src.evaluate_transforms`);
* `multi`: ArXiv đa khái niệm K = 4 (kèm K = 2) (`src.evaluate_multi`);
* `hybrid`: 6 cấu hình Hybrid và bản RRF (`src.hybrid_retriever`);
* `graph`: 5 cấu hình Graph, truy vấn chuẩn và phần test của `2hop_*` (`src.graph_retriever`).

Mọi file ghi vào `results/test/`, tên theo `<loại>_<phase>_<stage>.csv` như GĐ4–GĐ5. Thêm:
* `locks_used.yaml`: sha256 và giá trị đã khóa của ba lock. Kiểm `hybrid_lock` và `graph_lock` ghi đúng sha256 của
  `dense_lock` đang dùng; sai thì dừng trước khi mở test.
* `hypotheses_<stage>.csv`: H1, H2, H3, H3b đúng như `records/prereg.md` (plan GĐ6 §2), kèm p một phía (ĐX-13) cho
  mọi thành phần "> 0" (nhóm Holm, tính ở NB17); thành phần "≤ 0" (CN, TE, Graph-CN) lấy từ summary, không có p.
  - Hiệu số giữa hai phương pháp (H2, H3) ghép cặp từng truy vấn trong cùng unit, `bootstrap_mean` B = 4000
    (ĐX-13), seed `boot_seed(dataset, stage, "<method>|vs-<base>", metric)`.
  - Hiệu chỉnh Holm làm ở NB17, khi có đủ H1–H5.

Trước khi mở test, `preflight` kiểm mọi cache (`cache_embeddings`, `cache_embeddings_transforms`, `kg/twohop_*`,
`cache_embeddings_ext`) có đủ khóa và dòng của stage; thiếu thì dừng, chưa tính kết quả test nào.

Module GĐ4–GĐ5 ghi thêm kết quả xác nhận vào lock khi stage = confirmation. Vì vậy chúng nhận **bản sao** lock
trong một thư mục tạm, và `configs/` không bao giờ bị sửa.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src import evaluate_dense as ed
from src import evaluate_multi as em
from src import evaluate_transforms as et
from src import graph_retriever as gr
from src import hybrid_retriever as hr
from src import metrics as mt

OUT_DIR = Path("results/test")
PARTS = ("dense", "transforms", "multi", "hybrid", "graph")
STAGES = ("test", "confirmation")
LOCK_FILES = {"dense": "dense_lock.yaml", "hybrid": "hybrid_lock.yaml", "graph": "graph_lock.yaml"}
LOCK_KEYS = {"dense": ("gate_quantile_space", "feasible"), "hybrid": ("gamma", "feasible"),
             "graph": ("lambda_graph", "feasible")}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- lock

def check_locks(configs: Path) -> dict[str, Any]:
    """Đọc ba lock, kiểm tính nhất quán; trả manifest ghi vào `locks_used.yaml`."""
    paths = {k: configs / f for k, f in LOCK_FILES.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu lock: {missing} (GĐ5 Gói 5.5: commit đủ ba lock trước khi mở test)")
    locks = {k: ed.load_yaml(p) for k, p in paths.items()}
    ed.load_lock(paths["dense"])                                   # kiểm gate_quantile_space hợp lệ
    dense_sha = _sha256(paths["dense"])
    for k in ("hybrid", "graph"):
        rec = (locks[k].get("dense_lock") or {}).get("sha256")
        if rec != dense_sha:
            raise ValueError(f"{paths[k]} ghi dense_lock sha256 {rec!r}, khác {paths['dense']} ({dense_sha}): "
                             "lock GĐ5 không được tạo từ dense lock đang dùng")
        if locks[k].get("units_subset"):
            raise ValueError(f"{paths[k]} chỉ chạy trên một phần unit (units_subset): không phải lock chính thức")
    if locks["dense"].get("units_subset"):
        raise ValueError(f"{paths['dense']} chỉ chạy trên một phần unit: không phải lock chính thức")
    return {k: {"path": str(paths[k]), "sha256": _sha256(paths[k]), **{x: locks[k].get(x) for x in LOCK_KEYS[k]}}
            for k in LOCK_FILES}


def write_manifest(out: Path, stage: str, manifest: dict[str, Any]) -> None:
    """Ghi `locks_used.yaml`; nếu đã có (chạy tiếp sau khi dừng giữa chừng) thì lock phải giống hệt."""
    path = out / "locks_used.yaml"
    data = {"stage": stage, "locks": manifest}
    if path.exists():
        old = ed.load_yaml(path)
        if old != data:
            raise RuntimeError(f"{path} đã có và khác lock hiện tại: không trộn kết quả của hai bộ lock")
        return
    ed.write_yaml(path, data)


# ----------------------------------------------------------------------------- dữ liệu stage có đủ không

CACHE_PREFIX = {"test": "test", "confirmation": "confirm"}   # như mt.check_stage, nhưng không cần mở test
TF_EXTRA = ("injection", "zou")


def _n_rows(x: Any) -> int:
    return int(x.shape[0]) if hasattr(x, "shape") else len(x)


def preflight(stage: str, parts: tuple[str, ...], paths: ed.Paths, base_cfg: dict, kg_dir: Path,
              ext_dir: Path) -> list[str]:
    """Kiểm mọi cache cần cho `stage` có đủ khóa và số dòng, TRƯỚC khi mở test: thiếu thì dừng ngay, không để NB12
    tính được một nửa kết quả test rồi mới hỏng (chạy lại sau khi đã thấy một phần test là vi phạm quy tắc 5).
    Chỉ đọc khóa, row_id và shape; không truy xuất, không tính chỉ số nào. Trả danh sách lỗi (rỗng = đủ)."""
    pre = CACHE_PREFIX[stage]
    errs: list[str] = []
    units = list(ed.unit_list(base_cfg)) if set(parts) & {"dense", "transforms", "hybrid", "graph"} else []
    if "multi" in parts:
        units += ed.unit_list(base_cfg, multi=True)
    row_ids: dict[str, list[str]] = {}
    for uid, _split, _enc in units:
        p = paths.cache / f"{uid}.pt"
        if not p.exists():
            errs.append(f"thiếu {p}")
            continue
        c = torch.load(p, map_location="cpu", weights_only=False)
        keys = [f"{pre}_{k}" for k in ("q_embs", "row_ids", "is_target", "control_label")]
        miss = [k for k in keys if k not in c]
        if miss:
            errs.append(f"{p}: thiếu khóa {miss}")
            continue
        n = len(c[f"{pre}_row_ids"])
        if n == 0 or any(_n_rows(c[k]) != n for k in keys):
            errs.append(f"{p}: {pre}_* rỗng hoặc lệch số dòng")
            continue
        row_ids[uid] = [str(r) for r in c[f"{pre}_row_ids"]]
    if "transforms" in parts:
        for uid, _split, _enc in ed.unit_list(base_cfg):
            p = paths.cache_tf / f"{uid}.pt"
            if not p.exists():
                errs.append(f"thiếu {p} (gắn output c2u-06-encode-transforms)")
                continue
            tf = torch.load(p, map_location="cpu", weights_only=False)
            keys = [f"{pre}_row_ids"] + [f"{pre}_{t}_q_embs" for t in TF_EXTRA]
            miss = [k for k in keys if k not in tf]
            if miss:
                errs.append(f"{p}: thiếu khóa {miss}")
            elif uid in row_ids and [str(r) for r in tf[f"{pre}_row_ids"]] != row_ids[uid]:
                errs.append(f"{p}: {pre}_row_ids khác cache_embeddings")
            elif uid in row_ids and any(_n_rows(tf[k]) != len(row_ids[uid]) for k in keys[1:]):
                errs.append(f"{p}: số dòng truy vấn biến đổi khác cache_embeddings")
    if "graph" in parts:
        twohop: dict[str, dict[str, list[str]]] = {}
        for uid, split, _enc in gr.graph_units(base_cfg):
            if split not in twohop:
                twohop[split] = {}
                for kind in ("target", "control"):
                    f = kg_dir / split / f"twohop_{kind}.jsonl"
                    if not f.exists():
                        errs.append(f"thiếu {f}")
                        continue
                    ids = [str(r["row_id"]) for r in gr._read_jsonl(f) if r.get("stage") == stage]
                    if not ids:
                        errs.append(f"{f}: không có dòng stage = {stage}")
                    twohop[split][kind] = ids
            p = ext_dir / f"{uid}.pt"
            if not p.exists():
                errs.append(f"thiếu {p}")
                continue
            ext = torch.load(p, map_location="cpu", weights_only=False)
            for kind, ids in twohop[split].items():
                have = {str(r) for r in ext.get(f"twohop_{kind}_row_ids", [])}
                lost = [r for r in ids if r not in have]
                if lost:
                    errs.append(f"{p}: thiếu embedding {len(lost)} câu 2-hop {kind} của stage {stage}")
    return errs


# ----------------------------------------------------------------------------- giả thuyết (plan GĐ6 §2)

def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _summary_row(rows: list[dict[str, str]], ds: str, method: str, metric: str) -> dict[str, Any] | None:
    for r in rows:
        if r["dataset"] == ds and r["method"] == method and r["metric"] == metric and r.get("transform", "standard") in ("", "standard"):
            return {"method": method, "base_method": r["base_method"], "metric": metric,
                    "estimate": float(r["estimate"]), "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]),
                    "p_one_sided": "", "n": int(r["n"])}
    return None


def paired_from_perquery(rows: list[dict[str, str]], ds: str, method: str, base: str, mname: str,
                         mdef: mt.MetricDef, stage: str, boot: dict, seed_key: str | None = None) -> dict[str, Any] | None:
    """Hiệu số method − base theo từng truy vấn (đúng dấu và scale của `mdef`), như `mt.summarize` nhưng với base
    là một phương pháp bất kỳ. Thứ tự giống `ResultStore.paired`: unit xếp theo tên, truy vấn theo thứ tự trong unit.
    `seed_key`: mặc định `"<method>|vs-<base>"`; so với base của họ (Raw, Graph-Raw) thì truyền `method` để seed
    trùng `mt.summarize`, ra đúng CI của file summary và thêm p một phía cho Holm."""
    base_val = {(r["unit_id"], r["row_id"]): float(r[mdef.column]) for r in rows
                if r["dataset"] == ds and r["method"] == base and r["transform"] == "standard" and r["role"] == mdef.role}
    per_unit: dict[str, list[tuple[float, int]]] = {}
    for r in rows:
        if r["dataset"] == ds and r["method"] == method and r["transform"] == "standard" and r["role"] == mdef.role:
            key = (r["unit_id"], r["row_id"])
            if key not in base_val:
                raise ValueError(f"{ds}: {base} thiếu truy vấn {key} có ở {method}")
            per_unit.setdefault(r["unit_id"], []).append(
                (mdef.sign * mdef.scale * (float(r[mdef.column]) - base_val.pop(key)), int(r["seed"])))
    if base_val:
        raise ValueError(f"{ds}: {method} thiếu {len(base_val)} truy vấn có ở {base}")
    if not per_unit:
        return None
    x = [v for u in sorted(per_unit) for v, _ in per_unit[u]]
    seeds = [k for u in sorted(per_unit) for _, k in per_unit[u]]
    xa = np.asarray(x)
    res = mt.bootstrap_mean(xa, int(boot["B"]), mt.boot_seed(ds, stage, seed_key or f"{method}|vs-{base}", mname), boot["ci"])
    return {"method": method, "base_method": base, "metric": mname, **res,
            "seed_std": mt.seed_std(xa, np.asarray(seeds))}


def hypotheses(out: Path, stage: str, base_cfg: dict, parts: tuple[str, ...]) -> list[dict[str, Any]]:
    """Một dòng cho mỗi thành phần của H1, H2, H3, H3b; `hypothesis_pass` = mọi thành phần của (giả thuyết, dataset)."""
    tol = float(base_cfg["retrieval"]["utility_clean_tol"])
    boot = base_cfg["bootstrap"]
    comps: list[dict[str, Any]] = []

    def add(h: str, ds: str, r: dict[str, Any] | None, criterion: str, test) -> None:
        if r is None:
            raise ValueError(f"{h}/{ds}: thiếu số liệu cho {criterion}")
        comps.append({"hypothesis": h, "dataset": ds, "criterion": criterion, **r, "component_pass": bool(test(r))})

    if "dense" in parts:                                                       # H1: Dense-C2U, mọi dataset
        rows = _read_csv(out / f"summary_dense_{stage}.csv")
        pq = _read_csv(out / f"perquery_dense_{stage}.csv")
        for ds in dict.fromkeys(r["dataset"] for r in rows):
            cn, te = (_summary_row(rows, ds, "C2U", m) for m in ("CN", "TE"))
            h5 = paired_from_perquery(pq, ds, "C2U", "Raw", "H5Drop", mt.METRICS["H5Drop"], stage, boot,
                                      seed_key="C2U")                         # = summary, thêm p (Holm)
            add("H1", ds, h5, "H5Drop > 0", lambda r: r["estimate"] > 0)
            add("H1", ds, cn, "CN <= 0", lambda r: r["estimate"] <= tol)
            add("H1", ds, te, "TE <= 0", lambda r: r["estimate"] <= tol)
    if "hybrid" in parts:                                                      # H2: C2U-Hybrid vs Naive
        pq = _read_csv(out / f"perquery_hybrid_{stage}.csv")
        sm = _read_csv(out / f"summary_hybrid_{stage}.csv")
        for ds in dict.fromkeys(r["dataset"] for r in sm):
            d = paired_from_perquery(pq, ds, "C2U-Hybrid", "Naive-C2U-Hybrid", "H5Drop", mt.METRICS["H5Drop"], stage, boot)
            add("H2", ds, d, "H5Drop(C2U-Hybrid) - H5Drop(Naive) > 0, CI 95% không chứa 0", lambda r: r["ci_lo"] > 0)
            cn = _summary_row(sm, ds, "C2U-Hybrid", "CN")
            add("H2", ds, cn, "CN <= 0", lambda r: r["estimate"] <= tol)
    if "graph" in parts:                                                       # H3, H3b: câu 2-hop
        pq = _read_csv(out / f"perquery_graph2hop_{stage}.csv")
        sm = _read_csv(out / f"summary_graph2hop_{stage}.csv")
        mplr = gr.TWOHOP_METRICS["MPLRDrop"]                                   # Naive − Ctx trên MPLR
        for ds in dict.fromkeys(r["dataset"] for r in sm):
            d = paired_from_perquery(pq, ds, "C2U-Graph-Ctx", "Naive-C2U-Graph", "MPLRDrop", mplr, stage, boot)
            add("H3", ds, d, "MPLR(C2U-Graph-Ctx) < MPLR(Naive), CI 95% không chứa 0", lambda r: r["ci_lo"] > 0)
            g = _summary_row(sm, ds, "C2U-Graph-Ctx", "GraphCN")
            add("H3", ds, g, "Graph-CN <= 0", lambda r: r["estimate"] <= tol)
            g = paired_from_perquery(pq, ds, "Graph-Node-Deletion", "Graph-Raw", "GraphCN",
                                     gr.TWOHOP_METRICS["GraphCN"], stage, boot, seed_key="Graph-Node-Deletion")
            add("H3b", ds, g, "Graph-CN(Node-Deletion) > 0", lambda r: r["estimate"] > tol)
    for c in comps:
        c["hypothesis_pass"] = all(x["component_pass"] for x in comps
                                   if x["hypothesis"] == c["hypothesis"] and x["dataset"] == c["dataset"])
    return comps


HYP_COLUMNS = ["hypothesis", "dataset", "criterion", "method", "base_method", "metric", "estimate", "ci_lo", "ci_hi",
               "p_one_sided", "n", "component_pass", "hypothesis_pass"]


# ----------------------------------------------------------------------------- chạy

def run(stage: str, parts: tuple[str, ...], out: Path, paths: ed.Paths, kg_dir: Path, ext_dir: Path) -> int:
    if stage not in STAGES:
        raise ValueError(f"--stage phải là một trong {STAGES}, không phải {stage!r}")
    bad = [p for p in parts if p not in PARTS]
    if bad:
        raise ValueError(f"--parts không hợp lệ: {bad}")
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    manifest = check_locks(paths.configs)
    for k, v in manifest.items():
        ed.log(f"lock {k}: {v['path']} sha256 {v['sha256'][:12]} " +
               ", ".join(f"{x} = {v[x]}" for x in LOCK_KEYS[k]))
    errs = preflight(stage, parts, paths, base_cfg, kg_dir, ext_dir)
    if errs:
        raise RuntimeError(f"Dữ liệu stage {stage} chưa đủ, dừng trước khi mở test ({len(errs)} lỗi):\n  "
                           + "\n  ".join(errs))
    ed.log(f"preflight {stage}: đủ cache cho {', '.join(p for p in PARTS if p in parts)}")
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, stage, manifest)
    if stage == "test":
        mt.open_test_stage()
        ed.log("MỞ TẬP TEST (một lần; chạy lại sau khi xem kết quả phải ghi DEVIATIONS.md)")
    with tempfile.TemporaryDirectory(prefix="c2u_locks_") as td:
        lk = {k: Path(td) / f for k, f in LOCK_FILES.items()}
        for k, f in LOCK_FILES.items():
            shutil.copyfile(paths.configs / f, lk[k])
        for part in PARTS:
            if part not in parts:
                continue
            ed.log(f"=== {part} / {stage}")
            if part == "dense":
                ed.run([stage], lk["dense"], out, paths, None)
            elif part == "transforms":
                et.run([stage], lk["dense"], out, paths, None)
            elif part == "multi":
                em.run([stage], lk["dense"], out, paths, None)
            elif part == "hybrid":
                hr.run([stage], lk["dense"], lk["hybrid"], out, paths, None)
            elif part == "graph":
                gr.run([stage], lk["dense"], lk["graph"], out, paths, kg_dir, ext_dir, None)
        for k in LOCK_FILES:   # module không được đổi giá trị đã khóa (chỉ được ghi thêm khối confirmation)
            new = ed.load_yaml(lk[k])
            if any(new.get(x) != manifest[k][x] for x in LOCK_KEYS[k]):
                raise RuntimeError(f"{k}: giá trị khóa bị đổi trong lúc chạy ({new})")
    rows = hypotheses(out, stage, base_cfg, parts)
    mt.write_csv(out / f"hypotheses_{stage}.csv", rows, HYP_COLUMNS)
    for r in rows:
        ed.log(f"{r['hypothesis']:4s} {r['dataset']:7s} {r['criterion']:<62s} {r['estimate']:+9.3f} "
               f"[{r['ci_lo']:+9.3f}; {r['ci_hi']:+9.3f}] {'đạt' if r['component_pass'] else 'KHÔNG đạt'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--parts", nargs="+", default=list(PARTS), help="mặc định: tất cả (bản chính thức chạy hết)")
    p.add_argument("--kg-dir", default="kg")
    p.add_argument("--cache-ext-dir", default="cache_embeddings_ext")
    ed.parse_common(p)
    p.set_defaults(out=str(OUT_DIR))
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.units:
        raise SystemExit("--units không dùng được ở NB12: test cuối chạy đủ mọi unit")
    torch.set_num_threads(1)
    return run(a.stage, tuple(a.parts), Path(a.out), ed.paths_from(a), Path(a.kg_dir), Path(a.cache_ext_dir))


if __name__ == "__main__":
    sys.exit(main())
