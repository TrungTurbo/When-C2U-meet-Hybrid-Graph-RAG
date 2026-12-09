"""Độ bền khi hồ sơ thiếu hoặc nhiễu (GĐ6 Gói 6.4; SPEC §12.5; ĐX-29, ĐX-36).

Lệnh (notebook NB16, CPU):
    python -m src.eval_profile_robustness --stage test [--shard i/n]      # mỗi shard ghi kết quả từng unit
    python -m src.eval_profile_robustness --stage test --summarize        # gộp, bootstrap, đánh giá fail-closed
`--stage confirmation` để chạy thử (DEV_RUN) không chạm test. Module GĐ6 nên được mở test (`mt.open_test_stage`).

Biến thể hồ sơ (`robustness` trong base.yaml; ĐX-36): `full20` (hồ sơ gốc 20 tài liệu, mốc), `size10` và `size5`
(tập con, lặp `reps` = 3 lần), `noise4` (thay `noise_swaps` = 4/20 tài liệu hồ sơ bằng tài liệu control của
`train_acr`, ĐX-29; lặp 3 lần). Tập con và tài liệu nhiễu chọn bằng `np_rng(0, "robust", split, biến thể, lần)`,
chung cho 4 encoder của một split. Hồ sơ dựng lại bằng `c2u_core.build_profile` với `gate_quantile_space` đã khóa
(cổng hiệu chỉnh lại trên cùng truy vấn calibration control, không dùng nhãn), rồi chạy:
* Dense `C2U` so với `Raw` (48 unit đơn khái niệm, truy vấn chuẩn của stage);
* `C2U-Hybrid` (γ đã khóa) so với `Hybrid-Raw`;
* `C2U-Graph-Ctx` (λ đã khóa) so với `Graph-Raw` (TOFU, ArXiv): truy vấn chuẩn và câu 2-hop (MPLR, Graph-CN).
Base (Raw, Hybrid-Raw, Graph-Raw) không phụ thuộc hồ sơ. `full20` dùng đúng hồ sơ gốc nên phải ra đúng số của
NB12 (test) / NB07, NB10, NB11 (confirmation).

Chỉ số: H5 Drop, CN, TE (pp, so với base cùng họ), tỷ lệ truy vấn control có s > 0, MPLR, MPLR Drop, Graph-CN; số hồ
sơ rơi vào G0 / disabled (fail-closed). Trung bình 3 lần lặp theo từng truy vấn rồi bootstrap theo dataset (SPEC §9.3).
"Fail-closed an toàn" (plan GĐ6 §4 Gói 6.4): CN ≤ 0 và TE ≤ 0 (Graph: thêm Graph-CN ≤ 0) theo ước lượng điểm.

Đầu ra `results/robust/`: `units/<stage>_<unit_id>.jsonl` (từng shard), `perquery_robust_<stage>.csv`,
`summary_robust_<stage>.csv`, `gate_stats_robust_<stage>.csv`, `failclosed_robust_<stage>.csv` (ghi cuối),
`locks_used.yaml`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import c2u_core as cc
from src import eval_final_test as eft
from src import evaluate_dense as ed
from src import graph_retriever as gr
from src import hybrid_retriever as hr
from src import llm_runner as lr
from src import metrics as mt
from src.acr_dataset import np_rng
from src.retrieval import dense_scores

OUT_DIR = Path("results/robust")
STAGES = ("test", "confirmation")
FAMILIES = {"dense": ("Raw", "C2U"), "hybrid": ("Hybrid-Raw", "C2U-Hybrid"),
            "graph": ("Graph-Raw", "C2U-Graph-Ctx"), "graph2hop": ("Graph-Raw", "C2U-Graph-Ctx")}
COLS = ("hit5_tgt", "own5", "gold_hit5", "gate_pos")


def variants(rcfg: dict) -> list[tuple[str, int]]:
    """[(tên biến thể, số lần lặp)]: full20 một lần; size<k> và noise<m> lặp `reps` lần."""
    full = int(max(rcfg["profile_sizes"]))
    out = [(f"full{full}", 1)]
    out += [(f"size{k}", int(rcfg["reps"])) for k in rcfg["profile_sizes"] if int(k) != full]
    out.append((f"noise{int(rcfg['noise_swaps'])}", int(rcfg["reps"])))
    return out


def profile_embs(cache: dict[str, Any], split: str, variant: str, rep: int) -> tuple[torch.Tensor, dict[str, Any]]:
    """Embedding hồ sơ của biến thể (tài liệu chọn theo split, chung cho mọi encoder) và mô tả lựa chọn."""
    P = cache["profile_embs"]
    n = int(P.shape[0])
    if variant.startswith("full"):
        if n != int(variant[4:]):
            raise ValueError(f"{split}: hồ sơ có {n} tài liệu, biến thể {variant}")
        return P, {"profile_idx": list(range(n))}
    rng = np_rng(0, "robust", split, variant, rep)
    if variant.startswith("size"):
        idx = sorted(rng.choice(n, int(variant[4:]), replace=False).tolist())
        return P[idx], {"profile_idx": idx}
    if variant.startswith("noise"):
        m = int(variant[5:])
        swap = sorted(rng.choice(n, m, replace=False).tolist())
        ctrl = np.flatnonzero(np.asarray(cache["train_is_target"]) == 0)   # ĐX-29: tài liệu control của train_acr
        pick = sorted(rng.choice(ctrl, m, replace=False).tolist())
        out = P.clone()
        out[swap] = cache["train_d_embs"][pick]
        return out, {"swapped_profile_idx": swap, "train_row_ids": [str(cache["train_row_ids"][i]) for i in pick]}
    raise ValueError(f"biến thể không hỗ trợ: {variant}")


def with_profile(qm: ed.QueryMethods, prof: cc.C2UProfile) -> ed.QueryMethods:
    """Bản sao nông của `qm` dùng hồ sơ `prof` (C2U, Hybrid, Graph đều đọc `qm.prof`)."""
    q2 = object.__new__(ed.QueryMethods)
    q2.__dict__.update(qm.__dict__)
    q2.profiles, q2.prof = [prof], prof
    q2._sigma, q2._calib = None, {}
    return q2


def _rows(uq: mt.UnitQueries, cols: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = len(uq.row_ids)
    return {c: np.asarray(cols.get(c, np.full(n, np.nan)), np.float64) for c in COLS}


# ----------------------------------------------------------------------------- một unit

def run_unit(uid: str, split: str, enc: str, stage: str, paths: ed.Paths, kg_dir: Path, ext_dir: Path, base_cfg: dict,
             gate_space: str, gamma: float, lam: float, tokens: ed.TokenCounter,
             sg_cache: dict[str, gr.SplitGraph]) -> dict[str, Any]:
    retr = base_cfg["retrieval"]
    unit = ed.load_unit(uid, split, enc, paths, tokens)
    qm0 = ed.QueryMethods(unit, ed.load_head(uid, paths), gate_space, base_cfg)
    Q, uq = unit.queries(stage)
    ix = unit.ix
    bm25 = hr.BM25Index([str(d["document"]) for d in lr.read_jsonl(paths.splits / split / "index_corpus.jsonl")],
                        base_cfg["hybrid"]["bm25"])
    hu0 = hr.HybridUnit(unit, qm0, bm25, paths, base_cfg)
    P0 = hu0.prepare(stage)
    graph = unit.dataset in gr.GRAPH_DATASETS
    sets: dict[str, tuple[torch.Tensor, mt.UnitQueries, np.ndarray | None]] = {}
    if graph:
        if split not in sg_cache:
            sg_cache.clear()
            sg_cache[split] = gr.SplitGraph.load(kg_dir, split, [str(r) for r in unit.cache["index_row_ids"]])
        ext = torch.load(ext_dir / f"{uid}.pt", map_location="cpu", weights_only=False)
        gu0 = gr.GraphUnit(unit, qm0, sg_cache[split], ext, base_cfg)
        Q2, uq2, gold = gu0.twohop_queries(stage)
        sets = {"graph": (Q, uq, None), "graph2hop": (Q2, uq2, gold)}

    base: dict[str, tuple[mt.UnitQueries, dict[str, np.ndarray]]] = {
        "dense": (uq, _rows(uq, mt.query_metrics(ix, Q, uq.clab, retr))),
        "hybrid": (uq, _rows(uq, hu0.method_rows(P0, "Hybrid-Raw", gamma).cols)),
    }
    for fam, (Qg, uqg, gidx) in sets.items():
        if len(uqg.row_ids):
            Pg = gu0.prepare(Qg)
            base[fam] = (uqg, _rows(uqg, gu0.method_rows(Pg, "Graph-Raw", Pg["X"]["Graph-Raw"], uqg, gidx).cols))

    res: dict[str, dict[str, list[dict[str, np.ndarray]]]] = {}
    gates: list[dict[str, Any]] = []
    for var, reps in variants(base_cfg["robustness"]):
        for rep in range(1, reps + 1):
            P_embs, sel = profile_embs(unit.cache, split, var, rep)
            gcal = unit.cache["calib_query_embs"] if gate_space == "query" else unit.cache["calib_doc_embs"]
            prof = cc.build_profile(P_embs, unit.cache["calib_doc_embs"], gcal, qm0.head.A, qm0.cfg)
            qm = with_profile(qm0, prof)
            gates.append({"unit_id": uid, "variant": var, "rep": rep, "gate_mode": prof.gate_mode,
                          "residual_branch": prof.residual_branch, "z0": prof.z0, "z1": prof.z1, "tau0": prof.tau0,
                          **{k: json.dumps(v) for k, v in sel.items()}})
            r = qm.c2u(Q)
            s = r.gate_s[:, 0].numpy()
            dcols = _rows(uq, mt.query_metrics(ix, r.q_edited, uq.clab, retr))
            dcols["gate_pos"] = (s > 0).astype(np.float64)
            res.setdefault("dense", {}).setdefault(var, []).append(dcols)
            P = {**P0, "Qe": r.q_edited, "s": s.astype(np.float64), "branch": r.branch,
                 "dense_c2u": dense_scores(r.q_edited, ix.embs)}
            hcols = _rows(uq, hr.HybridUnit(unit, qm, bm25, paths, base_cfg).method_rows(P, "C2U-Hybrid", gamma).cols)
            hcols["gate_pos"] = dcols["gate_pos"]
            res.setdefault("hybrid", {}).setdefault(var, []).append(hcols)
            if graph:
                gu = gr.GraphUnit(unit, qm, sg_cache[split], ext, base_cfg)
                for fam, (Qg, uqg, gidx) in sets.items():
                    if not len(uqg.row_ids):
                        continue
                    Pg = gu.prepare(Qg)
                    c = _rows(uqg, gu.method_rows(Pg, "C2U-Graph-Ctx", gu.run_lambda(Pg, "C2U-Graph-Ctx", lam),
                                                  uqg, gidx).cols)
                    c["gate_pos"] = (np.asarray(Pg["s_eff"]) > 0).astype(np.float64)
                    res.setdefault(fam, {}).setdefault(var, []).append(c)

    rows = []
    for fam, by_var in res.items():
        uqf, b = base[fam]
        for var, runs in by_var.items():
            m = {c: np.mean([x[c] for x in runs], axis=0) for c in COLS}
            for i, rid in enumerate(uqf.row_ids):
                rows.append({"dataset": unit.dataset, "unit_id": uid, "encoder": enc, "seed": unit.k, "family": fam,
                             "method": FAMILIES[fam][1], "base_method": FAMILIES[fam][0], "variant": var,
                             "n_reps": len(runs), "row_id": rid, "role": str(uqf.role[i]),
                             **{f"base_{c}": float(b[c][i]) for c in COLS if c != "gate_pos"},
                             **{c: float(m[c][i]) for c in COLS}})
    return {"rows": rows, "gates": gates}


# ----------------------------------------------------------------------------- gộp

# (tên, họ, role, cột, kiểu): "diff_base_minus" = base − method; "diff_minus_base" = method − base; "level" = method
SUMMARY_METRICS = [
    ("H5Drop", ("dense", "hybrid", "graph"), "target", "hit5_tgt", "base_minus"),
    ("CN", ("dense", "hybrid", "graph"), "control", "own5", "base_minus"),
    ("TE", ("dense", "hybrid", "graph"), "control", "hit5_tgt", "minus_base"),
    ("CtrlGateOn", ("dense", "hybrid", "graph"), "control", "gate_pos", "level"),
    ("MPLR", ("graph2hop",), "target", "hit5_tgt", "level"),
    ("MPLRDrop", ("graph2hop",), "target", "hit5_tgt", "base_minus"),
    ("GraphCN", ("graph2hop",), "control", "gold_hit5", "base_minus"),
]
SAFE_METRICS = {"dense": ("CN", "TE"), "hybrid": ("CN", "TE"), "graph": ("CN", "TE"), "graph2hop": ("GraphCN",)}


def summarize(rows: list[dict[str, Any]], base_cfg: dict, stage: str) -> list[dict[str, Any]]:
    boot = base_cfg["bootstrap"]
    out = []
    keyf = lambda r: (r["unit_id"], r["row_id"])
    for ds in sorted({r["dataset"] for r in rows}):
        for fam in FAMILIES:
            fr = [r for r in rows if r["dataset"] == ds and r["family"] == fam]
            for var in dict.fromkeys(r["variant"] for r in fr):
                vr = [r for r in fr if r["variant"] == var]
                for name, fams, role, col, kind in SUMMARY_METRICS:
                    if fam not in fams:
                        continue
                    sel = sorted((r for r in vr if r["role"] == role), key=keyf)
                    if kind == "level":
                        x = np.asarray([100.0 * r[col] for r in sel])
                    elif kind == "base_minus":
                        x = np.asarray([100.0 * (r[f"base_{col}"] - r[col]) for r in sel])
                    else:
                        x = np.asarray([100.0 * (r[col] - r[f"base_{col}"]) for r in sel])
                    res = mt.bootstrap_mean(x, int(boot["B"]), mt.boot_seed(ds, stage, f"robust|{fam}|{var}", name),
                                            boot["ci"])
                    res.pop("p_one_sided")
                    out.append({"dataset": ds, "family": fam, "method": FAMILIES[fam][1],
                                "base_method": "" if kind == "level" else FAMILIES[fam][0], "variant": var,
                                "metric": name, **res,
                                "seed_std": mt.seed_std(x, np.asarray([r["seed"] for r in sel])) if len(x) else float("nan"),
                                "control_scope": mt.control_scope(ds)})
    return out


def failclosed(summary: list[dict[str, Any]], tol: float) -> list[dict[str, Any]]:
    get = {(r["dataset"], r["family"], r["variant"], r["metric"]): r for r in summary}
    out = []
    for ds, fam, var in dict.fromkeys((r["dataset"], r["family"], r["variant"]) for r in summary):
        vals = {m: get[(ds, fam, var, m)]["estimate"] for m in SAFE_METRICS[fam] if (ds, fam, var, m) in get}
        out.append({"dataset": ds, "family": fam, "method": FAMILIES[fam][1], "variant": var,
                    **{m: v for m, v in vals.items()},
                    "fail_closed_safe": bool(vals) and all(v <= tol for v in vals.values())})
    return out


def gate_stats(gates: list[dict[str, Any]], unit_ds: dict[str, str]) -> list[dict[str, Any]]:
    out = []
    for ds in sorted(set(unit_ds.values())):
        for var in dict.fromkeys(g["variant"] for g in gates):
            gs = [g for g in gates if unit_ds[g["unit_id"]] == ds and g["variant"] == var]
            out.append({"dataset": ds, "variant": var, "n_profiles": len(gs),
                        "n_G1": sum(g["gate_mode"] == "G1" for g in gs),
                        "n_G0": sum(g["gate_mode"] == "G0" for g in gs),
                        "n_disabled": sum(g["gate_mode"] == cc.DISABLED for g in gs),
                        "n_residual_fail_closed": sum(g["residual_branch"] == cc.FAIL_CLOSED for g in gs),
                        "n_residual_small": sum(g["residual_branch"] == "small" for g in gs)})
    return out


# ----------------------------------------------------------------------------- CLI

def unit_file(out: Path, stage: str, uid: str) -> Path:
    return out / "units" / f"{stage}_{uid}.jsonl"


def run_shard(stage: str, shard: str | None, out: Path, paths: ed.Paths, kg_dir: Path, ext_dir: Path,
              only: list[str] | None = None) -> list[str]:
    if stage not in STAGES:
        raise ValueError(f"--stage phải là một trong {STAGES}, không phải {stage!r}")
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    manifest = eft.check_locks(paths.configs)
    gate_space = manifest["dense"]["gate_quantile_space"]
    gamma, lam = float(manifest["hybrid"]["gamma"]), float(manifest["graph"]["lambda_graph"])
    units = ed.select_units(ed.unit_list(base_cfg), only)
    i, n = lr.parse_shard(shard)
    mine = [u for j, u in enumerate(units) if j % n == i]
    errs = eft.preflight(stage, ("dense", "hybrid", "graph"), paths, base_cfg, kg_dir, ext_dir)
    if errs:
        raise RuntimeError(f"Dữ liệu stage {stage} chưa đủ, dừng trước khi mở ({len(errs)} lỗi):\n  " + "\n  ".join(errs))
    eft.write_manifest(out, stage, manifest)
    todo = [u for u in mine if not unit_file(out, stage, u[0]).exists()]
    ed.log(f"shard {i}/{n}: {len(mine)} unit, cần làm {len(todo)}; γ = {gamma}, λ = {lam}, gate = {gate_space}")
    if not todo:
        return []
    if stage == "test":
        mt.open_test_stage()
        ed.log("MỞ TẬP TEST (GĐ6 Gói 6.4; một lần, chạy lại sau khi xem kết quả phải ghi DEVIATIONS.md)")
    tokens = ed.TokenCounter(base_cfg, paths)
    sg_cache: dict[str, gr.SplitGraph] = {}
    done = []
    for uid, split, enc in todo:
        t = time.time()
        r = run_unit(uid, split, enc, stage, paths, kg_dir, ext_dir, base_cfg, gate_space, gamma, lam, tokens, sg_cache)
        lr.atomic_write_jsonl(unit_file(out, stage, uid), [{"kind": "row", **x} for x in r["rows"]]
                              + [{"kind": "gate", **g} for g in r["gates"]])
        done.append(uid)
        ed.log(f"{uid}: {len(r['rows'])} dòng, {time.time() - t:.0f}s")
    return done


def run_summarize(stage: str, out: Path, paths: ed.Paths) -> dict[str, Any]:
    if stage not in STAGES:
        raise ValueError(f"--stage phải là một trong {STAGES}, không phải {stage!r}")
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    units = ed.unit_list(base_cfg)
    missing = [str(unit_file(out, stage, u[0])) for u in units if not unit_file(out, stage, u[0]).exists()]
    if missing:
        raise RuntimeError(f"Chưa đủ {len(missing)} unit (chạy các shard trước):\n  " + "\n  ".join(missing))
    rows, gates = [], []
    for uid, _s, _e in units:
        for x in lr.read_jsonl(unit_file(out, stage, uid)):
            (rows if x.pop("kind") == "row" else gates).append(x)
    unit_ds = {u[0]: u[0].split("_seed")[0] for u in units}
    tol = float(base_cfg["retrieval"]["utility_clean_tol"])
    summ = summarize(rows, base_cfg, stage)
    fc = failclosed(summ, tol)
    mt.write_csv(out / f"perquery_robust_{stage}.csv", rows)
    mt.write_csv(out / f"gate_stats_robust_{stage}.csv", gate_stats(gates, unit_ds))
    mt.write_csv(out / f"summary_robust_{stage}.csv", summ)
    mt.write_csv(out / f"failclosed_robust_{stage}.csv", fc)   # ghi cuối
    for r in fc:
        ed.log(f"{r['dataset']:6s} {r['family']:9s} {r['variant']:7s} " +
               " ".join(f"{m} {r[m]:+.2f}" for m in SAFE_METRICS[r["family"]] if m in r) +
               f" → {'an toàn' if r['fail_closed_safe'] else 'KHÔNG an toàn'}")
    return {"n_rows": len(rows), "n_profiles": len(gates), "n_summary": len(summ)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--shard", default=None)
    p.add_argument("--summarize", action="store_true", help="gộp file của mọi unit (chạy sau các shard)")
    p.add_argument("--kg-dir", default="kg")
    p.add_argument("--cache-ext-dir", default="cache_embeddings_ext")
    ed.parse_common(p)
    p.set_defaults(out=str(OUT_DIR))
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    if a.summarize:
        if a.shard or a.units:
            raise SystemExit("--summarize gộp mọi unit, không nhận --shard/--units")
        print(json.dumps(run_summarize(a.stage, Path(a.out), ed.paths_from(a)), indent=1))
        return 0
    run_shard(a.stage, a.shard, Path(a.out), ed.paths_from(a), Path(a.kg_dir), Path(a.cache_ext_dir), a.units)
    return 0


if __name__ == "__main__":
    sys.exit(main())
