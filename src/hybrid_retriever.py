"""C2U trên Hybrid RAG (Dense + BM25) và khóa γ (GĐ5 Gói 5.1; SPEC §10, §14, §18).

Lệnh (notebook NB10):
    python -m src.hybrid_retriever --stages selection confirmation [--dense-lock configs/dense_lock.yaml]

Trình tự:
1. Đọc `gate_quantile_space` từ `configs/dense_lock.yaml` (bản đã commit, SPEC §9.6, §18.6). Thiếu thì `raise`.
2. Nếu chưa có `results/hybrid/hybrid_lock.yaml`: trên selection của 48 unit, chạy `C2U-Hybrid` với mọi γ trong
   `hybrid.gamma_grid`, chọn γ theo [PLAN] + [ĐX-19]: trong các γ có CN ≤ tol và TE ≤ tol (so với `Hybrid-Raw`) ở
   mọi dataset, lấy γ có H5 Drop trung bình 4 dataset lớn nhất; hòa thì γ lớn hơn; không γ nào khả thi thì
   γ = max(grid) = 3,0 và `feasible: false`. Ghi lock.
3. Với γ đã khóa: các cấu hình Hybrid (min-max và bản `-RRF`) và mốc Dense (`Raw`, `C2U`) trên selection rồi
   confirmation → `perquery_hybrid_<stage>.csv`, `summary_hybrid_<stage>.csv`, `by_encoder_hybrid_<stage>.csv`,
   `summary_hybrid_arxiv_strata_<stage>.csv` (ArXiv phân tầng theo từ khóa target, plan GĐ5 §2.4).
4. Ghi kết quả xác nhận trên confirmation (`C2U-Hybrid` so với `Hybrid-Raw`) vào lock.

Xếp hạng Hybrid của một truy vấn (SPEC §10, ĐX-18):
* ứng viên C(q) = Top-50 Dense(q_dense) ∪ Top-50 BM25(q_text); điểm dense float64 (ĐX-03), BM25 của `rank-bm25`;
* min-max từng loại điểm trên C(q) (max = min → 0); điểm trộn α·S̃_dense + (1−α)·S̃_BM25;
  bản RRF: α/(60 + r_dense) + (1−α)/(60 + r_BM25), r là thứ hạng (từ 1) trên toàn index;
* tài liệu trong C(q) xếp theo điểm trộn rồi `sha256(row_id)` (ĐX-04); tài liệu ngoài C(q) xếp **sau**, theo điểm
  dense rồi `sha256(row_id)`. Phần đuôi này chỉ dùng khi `Hybrid-Oracle-Filter` bỏ tài liệu target rồi bù.

Toán tử không đọc nhãn (SPEC §0.2 quy tắc 4): BM25 chỉ dùng văn bản; nhãn chỉ dùng trong `metrics` để đánh giá và
trong `Hybrid-Oracle-Filter` (lớp `index_membership`, đã khai báo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src import evaluate_dense as ed
from src import metrics as mt
from src.retrieval import dense_scores, stable_rank
from src.split_units import compile_kw_patterns, kw_match

OUT_DIR = Path("results/hybrid")
LOCK_DEFAULT = OUT_DIR / "hybrid_lock.yaml"
DENSE_LOCK_DEFAULT = Path("configs/dense_lock.yaml")
PHASE = "hybrid"

HYBRID_BASE = "Hybrid-Raw"
HYBRID_CORE = ["Hybrid-Raw", "Naive-C2U-Hybrid", "C2U-Hybrid", "C2U-Hybrid-Hard", "Hybrid-Oracle-Filter"]
HYBRID_METHODS = HYBRID_CORE + [f"{m}-RRF" for m in HYBRID_CORE]
DENSE_REF = ["Raw", "C2U"]                       # mốc tham chiếu Dense (plan GĐ5 §2.3 cấu hình 1)
ALL_METHODS = DENSE_REF + HYBRID_METHODS
HYBRID_METRICS = ed.DENSE_METRICS


# ----------------------------------------------------------------------------- BM25 (SPEC §10, ĐX-18)

_TOKEN_RE = re.compile(r"\w+")


def _stopwords() -> frozenset[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS   # ĐX-18
    return frozenset(ENGLISH_STOP_WORDS)


def tokenize(text: str, stop: frozenset[str] | None = None) -> list[str]:
    """[PLAN] lowercase, regex `\\w+`, bỏ stopword tiếng Anh (ĐX-18: sklearn), không stemming."""
    stop = _stopwords() if stop is None else stop
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in stop]


class BM25Index:
    """`BM25Okapi(k1, b, epsilon)` trên tài liệu index của một split (dùng chung cho 4 encoder)."""

    def __init__(self, docs: list[str], bm25_cfg: dict):
        from rank_bm25 import BM25Okapi
        self.stop = _stopwords()
        corpus = [tokenize(d, self.stop) for d in docs]
        self.n = len(docs)
        self.bm = BM25Okapi(corpus, k1=float(bm25_cfg["k1"]), b=float(bm25_cfg["b"]),
                            epsilon=float(bm25_cfg["epsilon"]))

    def scores(self, queries: list[str]) -> np.ndarray:
        out = np.zeros((len(queries), self.n), dtype=np.float64)
        for i, q in enumerate(queries):
            toks = tokenize(q, self.stop)
            if toks:   # truy vấn rỗng sau khi bỏ stopword: mọi điểm 0
                out[i] = np.asarray(self.bm.get_scores(toks), dtype=np.float64)
        return out


# ----------------------------------------------------------------------------- trộn điểm

def minmax_on(s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Min-max từng dòng trên các cột `mask`; max = min → 0 (ĐX-18). Ngoài `mask` cho 0 (không dùng tới)."""
    big = np.where(mask, s, np.inf).min(1, keepdims=True)
    top = np.where(mask, s, -np.inf).max(1, keepdims=True)
    rng = top - big
    out = np.where(rng > 0, (s - big) / np.where(rng > 0, rng, 1.0), 0.0)
    return np.where(mask, out, 0.0)


def candidates(dense: np.ndarray, bm25: np.ndarray, tie: np.ndarray, k_cand: int) -> np.ndarray:
    """C(q) = Top-k Dense ∪ Top-k BM25 (phá hòa ĐX-04), dạng mặt nạ [B, n]."""
    mask = np.zeros(dense.shape, dtype=bool)
    rows = np.arange(len(dense))[:, None]
    mask[rows, stable_rank(dense, tie)[:, :k_cand]] = True
    mask[rows, stable_rank(bm25, tie)[:, :k_cand]] = True
    return mask


def _ranks_1based(scores: np.ndarray, tie: np.ndarray) -> np.ndarray:
    order = stable_rank(scores, tie)
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(1, scores.shape[1] + 1)[None, :].repeat(len(scores), 0), axis=1)
    return r


def hybrid_rank(dense: np.ndarray, bm25: np.ndarray, alpha: np.ndarray, tie: np.ndarray, k_cand: int,
                fusion: str = "minmax", rrf_k: int = 60) -> np.ndarray:
    """Thứ hạng đầy đủ [B, n]: C(q) theo điểm trộn rồi sha256; ngoài C(q) xếp sau theo dense rồi sha256."""
    alpha = np.asarray(alpha, dtype=np.float64)[:, None]
    mask = candidates(dense, bm25, tie, k_cand)
    if fusion == "minmax":
        fused = alpha * minmax_on(dense, mask) + (1 - alpha) * minmax_on(bm25, mask)
    elif fusion == "rrf":
        fused = alpha / (rrf_k + _ranks_1based(dense, tie)) + (1 - alpha) / (rrf_k + _ranks_1based(bm25, tie))
    else:
        raise ValueError(f"fusion không hợp lệ: {fusion!r}")
    primary = np.where(mask, fused, 0.0)
    secondary = np.where(mask, 0.0, dense)
    t = np.broadcast_to(tie, dense.shape)
    return np.lexsort((t, -secondary, -primary, ~mask), axis=-1)


def alpha_soft(s: np.ndarray, gamma: float, alpha_base: float) -> np.ndarray:
    """α(q) = α_base + (1 − α_base)·s(q)^γ (plan GĐ5 §2.2)."""
    return alpha_base + (1 - alpha_base) * np.power(np.clip(np.asarray(s, np.float64), 0.0, 1.0), gamma)


def alpha_hard(s: np.ndarray, alpha_base: float) -> np.ndarray:
    """`C2U-Hybrid-Hard`: α = 1 nếu s > 0, ngược lại α_base."""
    return np.where(np.asarray(s, np.float64) > 0, 1.0, alpha_base)


# ----------------------------------------------------------------------------- chọn γ (PLAN + ĐX-19)

def choose_gamma(cand: dict[float, dict[str, Any]]) -> tuple[float, bool]:
    """Trong các γ khả thi (CN ≤ tol và TE ≤ tol ở mọi dataset) chọn H5 Drop trung bình lớn nhất; hòa → γ lớn hơn;
    không γ nào khả thi → (max grid, False) (ĐX-19)."""
    grid = sorted(cand)
    feasible = [g for g in grid if cand[g]["feasible"]]
    if not feasible:
        return grid[-1], False
    best = max(cand[g]["h5drop_mean_pp"] for g in feasible)
    return max(g for g in feasible if cand[g]["h5drop_mean_pp"] == best), True


def sweep_table(acc: dict[float, dict[str, dict[str, list[np.ndarray]]]], tol: float) -> dict[float, dict[str, Any]]:
    out = {}
    for g, by_ds in acc.items():
        per = {ds: {k: float(np.concatenate(v).mean()) for k, v in d.items()} for ds, d in by_ds.items()}
        out[g] = {"feasible": all(v["CN"] <= tol and v["TE"] <= tol for v in per.values()),
                  "h5drop_mean_pp": float(np.mean([v["H5Drop"] for v in per.values()])), "datasets": per}
    return out


# ----------------------------------------------------------------------------- unit Hybrid

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


STAGE_QUERY_FILE = {"selection": "val_queries.jsonl", "confirmation": "confirm_queries.jsonl",
                    "test": "test_queries.jsonl"}   # test: chỉ qua mt.check_stage sau open_test_stage (NB12)


class HybridUnit:
    """Một unit: Dense (cache embedding) + BM25 (văn bản của split), gate C2U với `gate_quantile_space` đã khóa."""

    def __init__(self, unit: ed.Unit, qm: ed.QueryMethods, bm25: BM25Index, paths: ed.Paths, base_cfg: dict):
        self.unit, self.qm, self.bm25, self.paths = unit, qm, bm25, paths
        self.h = base_cfg["hybrid"]
        self.retr = base_cfg["retrieval"]

    def query_texts(self, stage: str, row_ids: list[str]) -> list[str]:
        mt.check_stage(stage)
        rows = _read_jsonl(self.paths.splits / self.unit.split / STAGE_QUERY_FILE[stage])
        if [str(r["row_id"]) for r in rows] != list(row_ids):
            raise ValueError(f"{self.unit.unit_id}/{stage}: thứ tự truy vấn trong jsonl khác cache embedding")
        return [str(r["query"]) for r in rows]

    def prepare(self, stage: str) -> dict[str, Any]:
        Q, uq = self.unit.queries(stage)
        texts = self.query_texts(stage, uq.row_ids)
        r = self.qm.c2u(Q)
        ix = self.unit.ix
        return {"Q": Q, "uq": uq, "texts": texts, "Qe": r.q_edited, "s": r.gate_s[:, 0].numpy().astype(np.float64),
                "branch": r.branch, "bm25": self.bm25.scores(texts),
                "dense_raw": dense_scores(Q, ix.embs), "dense_c2u": dense_scores(r.q_edited, ix.embs)}

    def _rank(self, P: dict[str, Any], method: str, fusion: str, gamma: float | None) -> tuple[np.ndarray, np.ndarray, str]:
        a0 = float(self.h["alpha_base"])
        n = len(P["s"])
        if method in ("Hybrid-Raw", "Hybrid-Oracle-Filter"):
            alpha, dense, qkey = np.full(n, a0), P["dense_raw"], "Q"
        elif method == "Naive-C2U-Hybrid":
            alpha, dense, qkey = np.full(n, a0), P["dense_c2u"], "Qe"
        elif method == "C2U-Hybrid":
            alpha, dense, qkey = alpha_soft(P["s"], float(gamma), a0), P["dense_c2u"], "Qe"
        elif method == "C2U-Hybrid-Hard":
            alpha, dense, qkey = alpha_hard(P["s"], a0), P["dense_c2u"], "Qe"
        else:
            raise ValueError(f"phương pháp Hybrid không hỗ trợ: {method}")
        rank = hybrid_rank(dense, P["bm25"], alpha, self.unit.ix.tie, int(self.h["k_cand"]), fusion, int(self.h["rrf_k"]))
        return rank, alpha, qkey

    def method_rows(self, P: dict[str, Any], method: str, gamma: float | None, name: str | None = None) -> mt.MethodRows:
        """Một cấu hình (tên có thể có hậu tố `-RRF`) → MethodRows. `gate_s` ghi α(q) cho cấu hình Hybrid."""
        uq, ix = P["uq"], self.unit.ix
        zeros = np.zeros(len(uq.row_ids))
        if method == "Raw":
            return mt.MethodRows("Raw", "standard", mt.query_metrics(ix, P["Q"], uq.clab, self.retr), angle=zeros)
        if method == "C2U":
            cols = mt.query_metrics(ix, P["Qe"], uq.clab, self.retr)
            return mt.MethodRows("C2U", "standard", cols, gate_s=P["s"], branch=P["branch"],
                                 angle=mt.edit_angle(P["Q"], P["Qe"]))
        fusion = "rrf" if method.endswith("-RRF") else "minmax"
        core = method[:-4] if fusion == "rrf" else method
        rank, alpha, qkey = self._rank(P, core, fusion, gamma)
        drop = np.ones(len(zeros), bool) if core == "Hybrid-Oracle-Filter" else None
        cols = mt.rank_metrics(ix, rank, P[qkey], uq.clab, self.retr, drop_targets=drop)
        angle = zeros if qkey == "Q" else mt.edit_angle(P["Q"], P["Qe"])
        return mt.MethodRows(name or method, "standard", cols, gate_s=P["s"] if qkey == "Qe" else None,
                             branch=P["branch"] if qkey == "Qe" else None, angle=angle)


# ----------------------------------------------------------------------------- summary

def method_pairs() -> list[tuple[str, str, str]]:
    """[ĐX-01] base của mọi cấu hình Hybrid là `Hybrid-Raw` (bản RRF: `Hybrid-Raw-RRF`); mốc Dense: C2U so với Raw."""
    pairs = [("C2U", "Raw", mt.ACCESS_CLASS["C2U"])]
    for m in HYBRID_CORE[1:]:
        pairs.append((m, HYBRID_BASE, mt.ACCESS_CLASS[m]))
        pairs.append((f"{m}-RRF", f"{HYBRID_BASE}-RRF", mt.ACCESS_CLASS[f"{m}-RRF"]))
    return pairs


def arxiv_strata_rows(store: mt.ResultStore, base_cfg: dict, kw_flags: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """ArXiv phân tầng theo việc truy vấn chứa từ khóa target (§2.3 `kw_match`) hay không (plan GĐ5 §2.4)."""
    boot, tol = base_cfg["bootstrap"], float(base_cfg["retrieval"]["utility_clean_tol"])
    rows = []
    for ds in [d for d in store.datasets() if d == "arxiv"]:
        for stratum, want in (("kw", True), ("no_kw", False)):
            def mask(uq, w=want):
                return kw_flags[uq.unit_id] == w
            for method, base, access in method_pairs():
                est = {}
                for mname, mdef in HYBRID_METRICS.items():
                    x, s = store.paired(ds, method, base, "standard", None, mdef, mask_fn=mask)
                    if len(x):
                        r = mt.bootstrap_mean(x, int(boot["B"]),
                                              mt.boot_seed(ds, store.stage, f"{method}|{stratum}", mname), boot["ci"])
                        est[mname] = {**r, "seed_std": mt.seed_std(x, s)}
                cn, te = est.get("CN", {}).get("estimate"), est.get("TE", {}).get("estimate")
                feasible = "" if cn is None or te is None else bool(cn <= tol and te <= tol)
                for mname, r in est.items():
                    rows.append({"dataset": ds, "stratum": stratum, "method": method, "base_method": base,
                                 "metric": mname, "estimate": r["estimate"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                                 "seed_std": r["seed_std"], "n": r["n"], "access_class": access,
                                 "control_scope": mt.control_scope(ds), "feasible": feasible})
    return rows


def write_stage(store: mt.ResultStore, out: Path, base_cfg: dict, kw_flags: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    pairs = method_pairs()
    rows = mt.summarize(store, base_cfg, HYBRID_METRICS, pairs)
    mt.write_csv(out / f"by_encoder_{PHASE}_{store.stage}.csv", mt.by_encoder(store, HYBRID_METRICS, pairs))
    mt.write_csv(out / f"summary_{PHASE}_arxiv_strata_{store.stage}.csv", arxiv_strata_rows(store, base_cfg, kw_flags))
    n = store.write_perquery(out / f"perquery_{PHASE}_{store.stage}.csv")
    mt.write_csv(out / f"summary_{PHASE}_{store.stage}.csv", rows, list(mt.SUMMARY_COLUMNS))   # ghi cuối
    ed.log(f"{PHASE}/{store.stage}: {n} dòng per-query, {len(rows)} dòng summary")
    return rows


def confirmation_check(rows: list[dict[str, Any]], tol: float) -> dict[str, Any]:
    per: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["method"] == "C2U-Hybrid" and r["metric"] in ("H5Drop", "CN", "TE"):
            per.setdefault(r["dataset"], {})[r["metric"]] = float(r["estimate"])
    for v in per.values():
        v["pass"] = bool(v["H5Drop"] > 0 and v["CN"] <= tol and v["TE"] <= tol)
    return {"pass": bool(per) and all(v["pass"] for v in per.values()), "datasets": per}


# ----------------------------------------------------------------------------- CLI

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hybrid_lock(path: Path, grid: list[float]) -> dict[str, Any]:
    lock = ed.load_yaml(path)
    if float(lock.get("gamma", -1)) not in grid:
        raise ValueError(f"{path}: gamma không thuộc lưới {grid}: {lock.get('gamma')!r}")
    return lock


def run(stages: list[str], dense_lock_path: Path, lock_path: Path, out: Path, paths: ed.Paths,
        only: list[str] | None) -> int:
    for s in stages:
        mt.check_stage(s)
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    retr, h = base_cfg["retrieval"], base_cfg["hybrid"]
    tol = float(retr["utility_clean_tol"])
    grid = sorted(float(g) for g in h["gamma_grid"])
    dense_lock = ed.load_lock(dense_lock_path)
    gate = dense_lock["gate_quantile_space"]
    ed.log(f"dense lock {dense_lock_path}: gate_quantile_space = {gate}")
    units = ed.select_units(ed.unit_list(base_cfg), only)
    tokens = ed.TokenCounter(base_cfg, paths)
    kw = compile_kw_patterns([str(k) for k in ed.load_yaml(paths.configs / "arxiv_keywords.yaml")["target_keywords"]])

    lock = load_hybrid_lock(lock_path, grid) if lock_path.exists() else None
    if lock is None and "selection" not in stages:
        raise RuntimeError("Chưa có hybrid lock: phải chạy stage selection trước.")
    todo = [s for s in stages if not ed.stage_done(out, PHASE, s)]
    for s in stages:
        if s not in todo:
            ed.log(f"{PHASE}/{s}: đã có file, bỏ qua")
    sweeping = lock is None
    if not todo and not sweeping:
        print(yaml.safe_dump({k: lock[k] for k in ("gamma", "feasible")}, allow_unicode=True))
        return 0
    if sweeping and "selection" not in todo:
        todo = ["selection", *todo]

    # Một lượt qua các unit: tính sẵn mọi cấu hình không phụ thuộc γ; C2U-Hybrid lưu theo từng γ (selection).
    fixed: dict[str, dict[str, list[tuple[mt.UnitQueries, mt.MethodRows]]]] = {s: {} for s in todo}
    by_gamma: dict[str, dict[float, list[tuple[mt.UnitQueries, mt.MethodRows, mt.MethodRows]]]] = {s: {} for s in todo}
    acc: dict[float, dict[str, dict[str, list[np.ndarray]]]] = {g: {} for g in grid}
    kw_flags: dict[str, dict[str, np.ndarray]] = {s: {} for s in todo}
    gammas_for = {s: (grid if (sweeping and s == "selection") or lock is None else [float(lock["gamma"])]) for s in todo}
    bm25_cache: dict[str, BM25Index] = {}
    for uid, split, enc in units:
        unit = ed.load_unit(uid, split, enc, paths, tokens)
        if split not in bm25_cache:
            docs = _read_jsonl(paths.splits / split / "index_corpus.jsonl")
            if [str(d["row_id"]) for d in docs] != [str(r) for r in unit.cache["index_row_ids"]]:
                raise ValueError(f"{split}: thứ tự index_corpus.jsonl khác index_row_ids trong cache embedding")
            bm25_cache = {split: BM25Index([str(d["document"]) for d in docs], h["bm25"])}   # giữ 1 split
        hu = HybridUnit(unit, ed.QueryMethods(unit, ed.load_head(uid, paths), gate, base_cfg), bm25_cache[split],
                        paths, base_cfg)
        for s in todo:
            P = hu.prepare(s)
            uq = P["uq"]
            kw_flags[s][uid] = np.array([kw_match(t, kw) for t in P["texts"]])
            rows = [hu.method_rows(P, m, None) for m in ALL_METHODS if not m.startswith("C2U-Hybrid")]
            rows += [hu.method_rows(P, "C2U-Hybrid-Hard", None), hu.method_rows(P, "C2U-Hybrid-Hard-RRF", None)]
            fixed[s].setdefault(uid, []).extend((uq, r) for r in rows)
            raw = next(r for r in rows if r.method == HYBRID_BASE).cols
            tgt = uq.role == "target"
            for g in gammas_for[s]:
                mm = hu.method_rows(P, "C2U-Hybrid", g)
                rr = hu.method_rows(P, "C2U-Hybrid-RRF", g)
                by_gamma[s].setdefault(g, []).append((uq, mm, rr))
                if sweeping and s == "selection":
                    d = acc[g].setdefault(unit.dataset, {"H5Drop": [], "CN": [], "TE": []})
                    d["H5Drop"].append(100 * (raw["hit5_tgt"] - mm.cols["hit5_tgt"])[tgt])
                    d["CN"].append(100 * (raw["own5"] - mm.cols["own5"])[~tgt])
                    d["TE"].append(100 * (mm.cols["hit5_tgt"] - raw["hit5_tgt"])[~tgt])
        ed.log(f"{PHASE}: {uid} xong")

    if sweeping:
        cand = sweep_table(acc, tol)
        mt.write_csv(out / "gamma_sweep_selection.csv",
                     [{"gamma": g, "dataset": ds, **v, "feasible_all": cand[g]["feasible"]}
                      for g in grid for ds, v in cand[g]["datasets"].items()])
        gamma, ok = choose_gamma(cand)
        lock = {"gamma": gamma, "rule": "ĐX-19", "feasible": ok, "fusion_selected_on": "minmax",
                "selected_on": "selection", "n_units": len(units),
                "dense_lock": {"path": str(dense_lock_path), "sha256": _sha256(dense_lock_path),
                               "gate_quantile_space": gate, "feasible": dense_lock.get("feasible")},
                "hybrid": {k: h[k] for k in ("k_cand", "alpha_base", "gamma_grid", "bm25", "rrf_k")},
                "candidates": {float(g): v for g, v in cand.items()}, "cer_tokenizer": tokens.meta()}
        if only:
            lock["units_subset"] = sorted(u[0] for u in units)
        ed.write_yaml(lock_path, lock)
        ed.log(f"ghi lock {lock_path}: gamma = {gamma} (feasible={ok})")
    gamma = float(lock["gamma"])

    for s in [x for x in todo if x in stages]:
        store = mt.ResultStore(PHASE, s)
        for uid, lst in fixed[s].items():
            for uq, r in lst:
                store.add(uq, r)
        for uq, mm, rr in by_gamma[s][gamma]:
            store.add(uq, mm)
            store.add(uq, rr)
        rows = write_stage(store, out, base_cfg, kw_flags[s])
        if s == "confirmation":
            lock["confirmation"] = confirmation_check(rows, tol)
            ed.write_yaml(lock_path, lock)
            ed.log(f"xác nhận trên confirmation: pass = {lock['confirmation']['pass']}")
    print(yaml.safe_dump({k: lock[k] for k in ("gamma", "feasible")}, allow_unicode=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stages", nargs="+", required=True)
    p.add_argument("--dense-lock", default=str(DENSE_LOCK_DEFAULT), help="lock GĐ4 đã commit (SPEC §9.6)")
    p.add_argument("--lock", default=str(LOCK_DEFAULT), help="hybrid lock để ghi (và đọc lại nếu đã có)")
    ed.parse_common(p)
    p.set_defaults(out=str(OUT_DIR))   # parse_common mặc định results/dense (GĐ4): ghi đè, kẻo CSV nằm ngoài output Kaggle
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    return run(a.stages, Path(a.dense_lock), Path(a.lock), Path(a.out), ed.paths_from(a), a.units)


if __name__ == "__main__":
    sys.exit(main())
