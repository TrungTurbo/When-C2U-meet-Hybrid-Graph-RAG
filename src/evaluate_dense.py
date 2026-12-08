"""Tái lập C2U trên Dense RAG và khóa `gate_quantile_space` (GĐ4 Gói 4.1; SPEC §9, §14, §18).

Lệnh (notebook NB07):
    python -m src.evaluate_dense --stages selection confirmation [--lock results/dense/dense_lock.yaml]

Trình tự:
1. Nếu chưa có file lock: chạy C2U với hai ứng viên `gate_quantile_space ∈ {query, doc}` trên selection của
   48 unit, chọn theo [ĐX-16] (ràng buộc CN ≤ 0, TE ≤ 0 ở mọi dataset; tối đa H5 Drop trung bình 4 dataset;
   hòa → `query`; không ứng viên nào khả thi → `query`, `feasible: false`), ghi lock. Có lock rồi thì đọc lại.
2. Với giá trị đã khóa: Raw, C2U và baseline P1–P2 trên selection rồi confirmation → `perquery_dense_<stage>.csv`,
   `summary_dense_<stage>.csv`, `by_encoder_dense_<stage>.csv`. Stage nào đã đủ file thì bỏ qua (SPEC §18.4).
3. Ghi kết quả xác nhận trên confirmation (H5 Drop > 0, CN ≤ 0, TE ≤ 0 từng dataset) vào lock.

Module này cũng chứa phần dùng chung cho `evaluate_transforms`, `evaluate_multi`, `ablation_acr`: nạp unit,
đếm token CER, đọc lock, áp các phương pháp phía truy vấn.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src import baselines as bl
from src import c2u_core as cc
from src import metrics as mt
from src.acr_dataset import parse_split_name

OUT_DIR = Path("results/dense")
LOCK_DEFAULT = OUT_DIR / "dense_lock.yaml"
GATE_CANDIDATES = ("query", "doc")
QUERY_SIDE = ["C2U", "Random", "Delta-Edit", "INLP", "LEACE", "RAG-Emb-Ctrl", "Delta-Edit-v14"]   # v14: phụ lục (ĐX-33)
DENSE_METHODS = ["Raw", *QUERY_SIDE, "Filter-and-Refill", "Rank-Router"]
DENSE_METRICS = {k: mt.METRICS[k] for k in ("H5Drop", "TC", "CN", "TE", "Prec5OwnLoss",
                                            "DensityDelta", "CERDelta", "AttackUtility")}


@dataclass
class Paths:
    splits: Path = Path("processed_splits")
    cache: Path = Path("cache_embeddings")
    cache_tf: Path = Path("cache_embeddings_transforms")
    ckpt: Path = Path("checkpoints")
    configs: Path = Path("configs")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- lock (SPEC §9.6)

def load_lock(path: str | Path | None) -> dict[str, Any]:
    """Đọc `gate_quantile_space` đã khóa. Thiếu file thì `raise`, KHÔNG rơi về mặc định `query` (SPEC §9.6)."""
    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"Thiếu file lock {path!r}: phải chạy src.evaluate_dense trước (SPEC §9.6).")
    lock = load_yaml(Path(path))
    if lock.get("gate_quantile_space") not in GATE_CANDIDATES:
        raise ValueError(f"{path}: gate_quantile_space không hợp lệ: {lock.get('gate_quantile_space')!r}")
    return lock


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- token CER (SPEC §9.2)

class TokenCounter:
    """Đếm token tài liệu index bằng tokenizer của LLM-GEN, revision ghim trong `configs/models_pinned.json`."""

    def __init__(self, base_cfg: dict, paths: Paths):
        self.hf_id = str(base_cfg["retrieval"]["cer"]["tokenizer"])
        pinned_path = paths.configs / "models_pinned.json"
        if not pinned_path.exists():
            raise FileNotFoundError(f"Thiếu {pinned_path}: notebook phải gọi kio.use_pinned_models() (gắn c2u-02-smoke).")
        pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
        if self.hf_id not in pinned:
            raise KeyError(f"{pinned_path} không có revision cho {self.hf_id}")
        self.revision = str(pinned[self.hf_id])
        self.paths = paths
        self._tok = None
        self._cache: dict[str, tuple[list[str], np.ndarray]] = {}

    def _tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.hf_id, revision=self.revision)
            log(f"tokenizer CER: {self.hf_id}@{self.revision[:12]}")
        return self._tok

    def counts(self, split: str, index_row_ids: list[str]) -> np.ndarray:
        if split not in self._cache:
            rows = [json.loads(l) for l in (self.paths.splits / split / "index_corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            tok = self._tokenizer()
            n = np.array([len(tok(r["document"], add_special_tokens=False)["input_ids"]) for r in rows], dtype=np.int64)
            self._cache[split] = ([str(r["row_id"]) for r in rows], n)
        ids, n = self._cache[split]
        if ids != list(index_row_ids):
            raise ValueError(f"{split}: thứ tự index_corpus.jsonl khác index_row_ids trong cache embedding")
        return n

    def meta(self) -> dict[str, str]:
        return {"hf_id": self.hf_id, "revision": self.revision}


# ----------------------------------------------------------------------------- unit

@dataclass
class Unit:
    unit_id: str
    split: str
    dataset: str
    k: int
    encoder: str
    cache: dict[str, Any]
    ix: mt.IndexView

    def queries(self, stage: str, concept: bool = False) -> tuple[torch.Tensor, mt.UnitQueries]:
        pre = mt.check_stage(stage)
        c = self.cache
        tgt = np.asarray(c[f"{pre}_is_target"]).astype(bool)
        uq = mt.UnitQueries(unit_id=self.unit_id, dataset=self.dataset, encoder=self.encoder, seed=self.k,
                            row_ids=[str(r) for r in c[f"{pre}_row_ids"]],
                            role=np.where(tgt, "target", "control").astype(object),
                            clab=np.asarray(list(c[f"{pre}_control_label"]), dtype=object),
                            concept=(np.where(tgt, np.asarray(list(c[f"{pre}_label"]), dtype=object), None)
                                     if concept else None))
        return c[f"{pre}_q_embs"].float().contiguous(), uq


def unit_list(base_cfg: dict, multi: bool = False) -> list[tuple[str, str, str]]:
    """[(unit_id, split, encoder)] theo thứ tự cố định: dataset theo config, seed 1..3, encoder theo config."""
    datasets = [base_cfg["dataset_multi"]] if multi else list(base_cfg["datasets_single"])
    out = []
    for ds in datasets:
        for k in range(1, len(base_cfg["seeds_split"]) + 1):
            for enc in base_cfg["encoders"]:
                out.append((f"{ds}_seed{k}_{enc}", f"{ds}_seed{k}", enc))
    return out


def select_units(all_units: list[tuple[str, str, str]], only: list[str] | None) -> list[tuple[str, str, str]]:
    if not only:
        return all_units
    keep = [u for u in all_units if u[0] in set(only)]
    missing = set(only) - {u[0] for u in keep}
    if missing:
        raise ValueError(f"unit không có: {sorted(missing)}")
    return keep


def load_unit(unit_id: str, split: str, encoder: str, paths: Paths, tokens: TokenCounter) -> Unit:
    dataset, k = parse_split_name(split)
    cache = torch.load(paths.cache / f"{unit_id}.pt", map_location="cpu", weights_only=False)
    ix = mt.IndexView.from_cache(cache, tokens.counts(split, list(cache["index_row_ids"])))
    return Unit(unit_id, split, dataset, k, encoder, cache, ix)


def load_head(unit_id: str, paths: Paths, tag: str | None = None) -> cc.ACRHead:
    p = paths.ckpt / (f"acr_{unit_id}_{tag}.pt" if tag else f"acr_{unit_id}.pt")
    if not p.exists():
        raise FileNotFoundError(f"Thiếu checkpoint ACR {p} (gắn output c2u-04-acr)")
    return cc.ACRHead.from_checkpoint(p)


# ----------------------------------------------------------------------------- phương pháp phía truy vấn

class QueryMethods:
    """Các phương pháp sửa truy vấn cho một unit, với `gate_quantile_space` cho trước."""

    def __init__(self, unit: Unit, head: cc.ACRHead, gate_space: str, base_cfg: dict, concepts: list[str] | None = None):
        self.unit, self.head, self.cfg = unit, head, base_cfg["c2u"]
        self.profiles = cc.unit_concept_profiles(unit.cache, head, self.cfg, gate_space, concepts)
        self.prof = self.profiles[0]
        self._sigma: float | None = None
        self._calib: dict[str, Any] = {}

    # -- C2U (SPEC §8.4)
    def c2u(self, Q32: torch.Tensor) -> cc.C2UEditResult:
        return cc.edit_queries(Q32, [self.prof], self.head, self.cfg)

    # -- Random: σ hiệu chỉnh trên selection (stage chuẩn), dùng lại cho stage khác và mọi biến đổi
    def sigma(self) -> float:
        if self._sigma is None:
            Qv, uq = self.unit.queries("selection")
            res = self.c2u(Qv)
            target = float((res.q_edited.double() - Qv.double()).norm(dim=1).mean())
            self._sigma = bl.calibrate_sigma(Qv, bl.query_noise(uq.row_ids, Qv.shape[1], self.unit.unit_id), target)
        return self._sigma

    def _calibration(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.unit.cache   # ngoại lệ đã khai báo: lớp "+400 mẫu calibration có nhãn" (SPEC §0.2 quy tắc 4)
        return c["calib_labeled_embs"].double().numpy(), np.asarray(c["calib_labeled_is_target"]).astype(np.int64)

    def _fit(self, name: str):
        if name not in self._calib:
            X, y = self._calibration()
            self._calib[name] = {"INLP": lambda: bl.inlp_projection(X, y, 10), "LEACE": lambda: bl.leace_eraser(X, y),
                                 "RAG-Emb-Ctrl": lambda: bl.rag_emb_ctrl_dir(X, y)}[name]()
        return self._calib[name]

    def edit(self, method: str, Q32: torch.Tensor, row_ids: list[str]) -> tuple[torch.Tensor, np.ndarray | None, list[str] | None]:
        """Trả (q', gate_s, branch)."""
        if method == "C2U":
            r = self.c2u(Q32)
            return r.q_edited, r.gate_s[:, 0].numpy(), r.branch
        if method == "Random":
            return bl.random_edit(Q32, bl.query_noise(row_ids, Q32.shape[1], self.unit.unit_id), self.sigma()), None, None
        if method == "Delta-Edit":   # ĐX-33
            r = self.c2u(Q32)
            return bl.delta_edit(Q32, r.q_edited, self.head), r.gate_s[:, 0].numpy(), None
        if method == "Delta-Edit-v14":   # ĐX-14 cũ, chỉ báo cáo ở phụ lục
            return bl.delta_edit_v14(Q32, self.prof, self.head, self.cfg), self.prof.gate_fn(Q32).numpy(), None
        if method == "INLP":
            return bl.apply_projection(Q32, self._fit("INLP")), None, None
        if method == "LEACE":
            return bl.leace_edit(Q32, self._fit("LEACE")), None, None
        if method == "RAG-Emb-Ctrl":
            return bl.rag_emb_ctrl_edit(Q32, self._fit("RAG-Emb-Ctrl")), None, None
        raise ValueError(f"phương pháp không hỗ trợ: {method}")


def eval_methods(store: mt.ResultStore, unit: Unit, qm: QueryMethods, Q32: torch.Tensor, uq: mt.UnitQueries,
                 methods: list[str], transform: str, retr_cfg: dict) -> dict[str, np.ndarray]:
    """Chạy `methods` trên một bộ truy vấn và thêm vào `store`. Trả chỉ số của Raw."""
    raw = mt.query_metrics(unit.ix, Q32, uq.clab, retr_cfg, uq.concept)
    zeros = np.zeros(len(uq.row_ids))
    for m in methods:
        if m == "Raw":
            store.add(uq, mt.MethodRows("Raw", transform, raw, angle=zeros))
        elif m in ("Filter-and-Refill", "Rank-Router"):
            mask = (np.ones(len(zeros), bool) if m == "Filter-and-Refill" else bl.rank_router_mask(raw["_top5_n_target"]))
            cols = mt.query_metrics(unit.ix, Q32, uq.clab, retr_cfg, uq.concept, drop_targets=mask)
            store.add(uq, mt.MethodRows(m, transform, cols, angle=zeros))
        else:
            Qm, s, br = qm.edit(m, Q32, uq.row_ids)
            cols = mt.query_metrics(unit.ix, Qm, uq.clab, retr_cfg, uq.concept)
            store.add(uq, mt.MethodRows(m, transform, cols, gate_s=s, branch=br, angle=mt.edit_angle(Q32, Qm)))
    return raw


def method_pairs(methods: list[str], base: str = "Raw") -> list[tuple[str, str, str]]:
    return [(m, base, mt.ACCESS_CLASS[m]) for m in methods if m != base]


def write_stage(store: mt.ResultStore, out: Path, phase: str, base_cfg: dict, methods: list[str],
                metrics: dict[str, mt.MetricDef], transforms: list[str] | None = None) -> list[dict[str, Any]]:
    pairs = method_pairs(methods)
    rows = mt.summarize(store, base_cfg, metrics, pairs, transforms)
    cols = mt.SUMMARY_COLUMNS + (["transform"] if transforms is not None else [])
    mt.write_csv(out / f"by_encoder_{phase}_{store.stage}.csv", mt.by_encoder(store, metrics, pairs, transforms))
    n = store.write_perquery(out / f"perquery_{phase}_{store.stage}.csv")
    mt.write_csv(out / f"summary_{phase}_{store.stage}.csv", rows, list(cols))   # ghi cuối: có summary = stage xong
    log(f"{phase}/{store.stage}: {n} dòng per-query, {len(rows)} dòng summary")
    return rows


def stage_done(out: Path, phase: str, stage: str) -> bool:
    return all((out / f"{p}_{phase}_{stage}.csv").exists() for p in ("perquery", "summary"))


# ----------------------------------------------------------------------------- chọn gate_quantile_space (ĐX-16)

def select_gate_space(units: list[tuple[str, str, str]], paths: Paths, base_cfg: dict, tokens: TokenCounter,
                      out: Path) -> dict[str, Any]:
    retr, tol = base_cfg["retrieval"], float(base_cfg["retrieval"]["utility_clean_tol"])
    acc: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {g: {} for g in GATE_CANDIDATES}
    for uid, split, enc in units:
        unit = load_unit(uid, split, enc, paths, tokens)
        head = load_head(uid, paths)
        Q, uq = unit.queries("selection")
        raw = mt.query_metrics(unit.ix, Q, uq.clab, retr)
        tgt = uq.role == "target"
        for g in GATE_CANDIDATES:
            qm = QueryMethods(unit, head, g, base_cfg)
            m = mt.query_metrics(unit.ix, qm.c2u(Q).q_edited, uq.clab, retr)
            d = acc[g].setdefault(unit.dataset, {"H5Drop": [], "CN": [], "TE": []})
            d["H5Drop"].append(100 * (raw["hit5_tgt"] - m["hit5_tgt"])[tgt])
            d["CN"].append(100 * (raw["own5"] - m["own5"])[~tgt])
            d["TE"].append(100 * (m["hit5_tgt"] - raw["hit5_tgt"])[~tgt])
        log(f"chọn gate: {uid} xong")
    cand: dict[str, Any] = {}
    table = []
    for g in GATE_CANDIDATES:
        per = {ds: {k: float(np.concatenate(v).mean()) for k, v in d.items()} for ds, d in acc[g].items()}
        feas = all(v["CN"] <= tol and v["TE"] <= tol for v in per.values())
        h5 = float(np.mean([v["H5Drop"] for v in per.values()]))
        cand[g] = {"feasible": feas, "h5drop_mean_pp": h5, "datasets": per}
        table += [{"gate_quantile_space": g, "dataset": ds, **v, "feasible_all": feas} for ds, v in per.items()]
    mt.write_csv(out / "gate_space_selection.csv", table)
    chosen, ok = choose_gate(cand)
    return {"gate_quantile_space": chosen, "rule": "ĐX-16", "feasible": ok, "n_units": len(units),
            "selected_on": "selection", "candidates": cand}


def choose_gate(cand: dict[str, dict[str, Any]]) -> tuple[str, bool]:
    """ĐX-16: trong các ứng viên khả thi (CN ≤ tol và TE ≤ tol ở mọi dataset) chọn H5 Drop trung bình lớn nhất,
    hòa thì `query`; không ứng viên nào khả thi → (`query`, False)."""
    feasible = [g for g in GATE_CANDIDATES if cand[g]["feasible"]]
    if not feasible:
        return "query", False
    best = max(cand[g]["h5drop_mean_pp"] for g in feasible)
    return next(g for g in GATE_CANDIDATES if g in feasible and cand[g]["h5drop_mean_pp"] == best), True


def confirmation_check(rows: list[dict[str, Any]], tol: float) -> dict[str, Any]:
    per: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["method"] == "C2U" and r["metric"] in ("H5Drop", "CN", "TE"):
            per.setdefault(r["dataset"], {})[r["metric"]] = float(r["estimate"])
    for v in per.values():
        v["pass"] = bool(v["H5Drop"] > 0 and v["CN"] <= tol and v["TE"] <= tol)
    return {"pass": bool(per) and all(v["pass"] for v in per.values()), "datasets": per}


# ----------------------------------------------------------------------------- CLI

def run(stages: list[str], lock_path: Path, out: Path, paths: Paths, only: list[str] | None) -> int:
    for s in stages:
        mt.check_stage(s)
    base_cfg = load_yaml(paths.configs / "base.yaml")
    retr = base_cfg["retrieval"]
    units = select_units(unit_list(base_cfg), only)
    tokens = TokenCounter(base_cfg, paths)
    if lock_path.exists():
        lock = load_lock(lock_path)
        log(f"đã có lock {lock_path}: gate_quantile_space = {lock['gate_quantile_space']}")
    else:
        if "selection" not in stages:
            raise RuntimeError("Chưa có lock: phải chạy stage selection trước (SPEC §9.6).")
        lock = select_gate_space(units, paths, base_cfg, tokens, out)
        lock["cer_tokenizer"] = tokens.meta()
        if only:
            lock["units_subset"] = sorted(u[0] for u in units)
        write_yaml(lock_path, lock)
        log(f"ghi lock {lock_path}: gate_quantile_space = {lock['gate_quantile_space']} (feasible={lock['feasible']})")
    gate = lock["gate_quantile_space"]
    todo = [s for s in stages if not stage_done(out, "dense", s)]
    for s in stages:
        if s not in todo:
            log(f"dense/{s}: đã có file, bỏ qua")
    if todo:
        stores = {s: mt.ResultStore("dense", s) for s in todo}
        sigmas = []
        for uid, split, enc in units:
            unit = load_unit(uid, split, enc, paths, tokens)
            qm = QueryMethods(unit, load_head(uid, paths), gate, base_cfg)
            for s in todo:
                Q, uq = unit.queries(s)
                eval_methods(stores[s], unit, qm, Q, uq, DENSE_METHODS, "standard", retr)
            sigmas.append({"unit_id": uid, "sigma": qm.sigma(), "gate_mode": qm.prof.gate_mode,
                           "residual_branch": qm.prof.residual_branch})
            log(f"dense: {uid} xong (σ_Random = {qm.sigma():.6g})")
        mt.write_csv(out / "random_sigma.csv", sigmas)
        for s in todo:
            rows = write_stage(stores[s], out, "dense", base_cfg, DENSE_METHODS, DENSE_METRICS)
            if s == "confirmation":
                lock["confirmation"] = confirmation_check(rows, float(retr["utility_clean_tol"]))
                write_yaml(lock_path, lock)
                log(f"xác nhận trên confirmation: pass = {lock['confirmation']['pass']}")
    print(yaml.safe_dump({k: lock[k] for k in ("gate_quantile_space", "feasible")}, allow_unicode=True))
    return 0


def parse_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default=str(OUT_DIR))
    p.add_argument("--units", nargs="*", default=None, help="chỉ chạy các unit này (để thử; bản chính thức chạy hết)")
    p.add_argument("--splits-dir", default="processed_splits")
    p.add_argument("--cache-dir", default="cache_embeddings")
    p.add_argument("--cache-tf-dir", default="cache_embeddings_transforms")
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--configs-dir", default="configs")


def paths_from(a: argparse.Namespace) -> Paths:
    return Paths(Path(a.splits_dir), Path(a.cache_dir), Path(a.cache_tf_dir), Path(a.ckpt_dir), Path(a.configs_dir))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stages", nargs="+", required=True)
    p.add_argument("--lock", default=str(LOCK_DEFAULT), help="file lock để ghi (và đọc lại nếu đã có)")
    parse_common(p)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    return run(a.stages, Path(a.lock), Path(a.out), paths_from(a), a.units)


if __name__ == "__main__":
    sys.exit(main())
