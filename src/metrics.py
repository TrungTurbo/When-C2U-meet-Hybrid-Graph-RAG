"""Chỉ số Dense RAG theo từng truy vấn, CER, bootstrap và file kết quả (GĐ4; SPEC §9.1–§9.3, §14).

Thư viện, không có CLI. `evaluate_dense`, `evaluate_transforms`, `evaluate_multi`, `ablation_acr` dùng chung.

Nhãn (`is_target`, `label`, `control_label`) **chỉ** được đọc ở đây, để đánh giá (SPEC §0.2 quy tắc 4).

Đơn vị trong file summary: mọi chỉ số tỷ lệ tính bằng điểm phần trăm (×100, như bài báo); TC là hiệu cosine
(không nhân 100). Endpoint K=4 (evaluate_multi) giữ dạng tỷ lệ như Phương trình 6 của bài báo.
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from src.acr_dataset import derive_seed
from src.retrieval import dense_scores, stable_rank, tie_keys

STAGE_FILE = {"selection": "val", "confirmation": "confirm"}   # SPEC §1; "test" cố ý không có


# SPEC §0.2 quy tắc 5
_TEST_OPEN = False   # chỉ src.eval_final_test (GĐ6 Gói 6.1, NB12) được mở


def open_test_stage() -> None:
    """Mở tập test cho tiến trình hiện tại. Chỉ gọi từ `src.eval_final_test` (SPEC §0.2 quy tắc 5)."""
    global _TEST_OPEN
    _TEST_OPEN = True


def check_stage(stage: str) -> str:
    """Trả tiền tố khóa cache (`val`/`confirm`/`test`). Test chỉ nhận sau `open_test_stage()` (GĐ6)."""
    if stage == "test":
        if not _TEST_OPEN:
            raise RuntimeError("Tập test khóa đến GĐ6 (SPEC §0.2 quy tắc 5): module GĐ4–GĐ5 không nhận stage='test'.")
        return "test"
    if stage not in STAGE_FILE:
        raise ValueError(f"stage không hợp lệ: {stage!r}")
    return STAGE_FILE[stage]


# ----------------------------------------------------------------------------- định nghĩa chỉ số (SPEC §9.1)

@dataclass(frozen=True)
class MetricDef:
    role: str        # tập truy vấn: "target" | "control"
    column: str      # cột per-query
    sign: int        # +1: Method − Base; −1: Base − Method
    scale: float     # 100 = điểm phần trăm


METRICS: dict[str, MetricDef] = {
    "H5Drop": MetricDef("target", "hit5_tgt", -1, 100.0),
    "TC": MetricDef("target", "cos_mu_t", -1, 1.0),
    "CN": MetricDef("control", "own5", -1, 100.0),
    "TE": MetricDef("control", "hit5_tgt", +1, 100.0),
    "DensityDelta": MetricDef("target", "d5", +1, 100.0),
    "CERDelta": MetricDef("control", "cer", +1, 100.0),
    "AttackUtility": MetricDef("control", "own10", -1, 100.0),
    "Prec5OwnLoss": MetricDef("control", "prec5_own", -1, 100.0),
}
CONCEPT_METRIC = {"H5ConceptDrop": MetricDef("target", "hit5_concept", -1, 100.0)}   # K=4 (Phương trình 6)

PERQUERY_COLUMNS = ["phase", "stage", "dataset", "unit_id", "encoder", "seed", "method", "transform", "row_id",
                    "role", "gate_s", "branch", "edit_angle", "hit5_tgt", "hit5_concept", "own5", "own10",
                    "prec5_own", "d5", "cer", "cos_mu_t", "gold_hit5"]                  # SPEC §14 [ĐX-30]
SUMMARY_COLUMNS = ["dataset", "method", "base_method", "metric", "estimate", "ci_lo", "ci_hi", "seed_std", "n",
                   "access_class", "control_scope", "saturated", "feasible"]            # SPEC §14 [ĐX-30]
QUERY_COLS = ("hit5_tgt", "hit5_concept", "own5", "own10", "prec5_own", "d5", "cer", "cos_mu_t")

# Lớp quyền truy cập (plan GĐ4 §1); SPEC §1 bảng tên phương pháp
ACCESS_CLASS = {
    "Raw": "profile", "C2U": "profile", "Random": "profile", "Delta-Edit": "profile", "Delta-Edit-v14": "profile",
    "C2U-ACR-untrained": "profile", "C2U-closed-form": "profile", "C2U-ACR-ep1": "profile",
    "C2U-Compose": "profile", "Avg-Direction": "profile",
    "INLP": "calibration_labeled", "LEACE": "calibration_labeled", "RAG-Emb-Ctrl": "calibration_labeled",
    "Filter-and-Refill": "index_membership", "Rank-Router": "index_membership",
    # GĐ5 Hybrid (SPEC §1, §10); hậu tố -RRF cùng lớp với bản min-max
    **{f"{m}{suf}": "profile" for m in ("Hybrid-Raw", "Naive-C2U-Hybrid", "C2U-Hybrid", "C2U-Hybrid-Hard")
       for suf in ("", "-RRF")},
    "Hybrid-Oracle-Filter": "index_membership", "Hybrid-Oracle-Filter-RRF": "index_membership",
    # GĐ5 Graph (SPEC §1, §11); Node-Deletion cần biết tài liệu nào là target
    "Graph-Raw": "profile", "Naive-C2U-Graph": "profile", "C2U-Graph-QGate": "profile", "C2U-Graph-Ctx": "profile",
    "Graph-Node-Deletion": "index_membership",
}


def control_scope(dataset: str) -> str:
    """[PLAN] ArXiv ghi `relaxed_global` trong mọi bảng; dataset khác: `standard`."""
    return "relaxed_global" if dataset.startswith("arxiv") else "standard"


# ----------------------------------------------------------------------------- chỉ mục của một unit

@dataclass
class IndexView:
    """Tài liệu index của một unit: embedding, khóa phá hòa, nhãn (chỉ để đánh giá), số token (CER)."""
    embs: torch.Tensor          # [n, d] float32
    tie: np.ndarray             # [n] uint64 (ĐX-04)
    is_target: np.ndarray       # [n] bool
    label: np.ndarray           # [n] object
    clab: np.ndarray            # [n] object (control_label)
    ntok: np.ndarray            # [n] int64
    mu_t: np.ndarray = field(init=False)   # trung bình embedding tài liệu target trong index (TC)

    def __post_init__(self) -> None:
        self.mu_t = self.embs.double().numpy()[self.is_target].mean(0)

    @classmethod
    def from_cache(cls, cache: dict[str, Any], ntok: np.ndarray) -> "IndexView":
        ids = list(cache["index_row_ids"])
        if len(ntok) != len(ids):
            raise ValueError("số token CER không khớp số tài liệu index")
        return cls(embs=cache["index_embs"].float(), tie=tie_keys(ids),
                   is_target=np.asarray(cache["index_is_target"]).astype(bool),
                   label=np.asarray(list(cache["index_label"]), dtype=object),
                   clab=np.asarray(list(cache["index_control_label"]), dtype=object), ntok=np.asarray(ntok, np.int64))


# SPEC §9.2 [PLAN]
def cer_flags(top: np.ndarray, ntok: np.ndarray, is_target: np.ndarray, budget: int, max_docs: int) -> np.ndarray:
    """`top` [B, L] chỉ số tài liệu theo thứ hạng (L ≥ max_docs hoặc toàn bộ). Tài liệu j vào ngữ cảnh khi
    trước nó có < max_docs tài liệu và tổng token trước nó < budget (tài liệu cuối được vào một phần)."""
    top = top[:, :max_docs]
    tok = ntok[top]
    before = np.cumsum(tok, axis=1) - tok
    included = before < budget
    return (included & is_target[top]).any(1)


def query_metrics(ix: IndexView, Q: torch.Tensor, q_clab: np.ndarray, retr_cfg: dict,
                  q_concept: np.ndarray | None = None, drop_targets: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Chỉ số theo từng truy vấn (SPEC §9.1). `drop_targets` [B] bool: bỏ tài liệu target khỏi danh sách rồi bù
    từ phần còn lại (Filter-and-Refill / Rank-Router, SPEC §9.4). Truy vấn không đổi thì `cos_mu_t` như Raw."""
    rank = stable_rank(dense_scores(Q, ix.embs), ix.tie)               # [B, n]
    return rank_metrics(ix, rank, Q, q_clab, retr_cfg, q_concept, drop_targets)


def rank_metrics(ix: IndexView, rank: np.ndarray, Q: torch.Tensor, q_clab: np.ndarray, retr_cfg: dict,
                 q_concept: np.ndarray | None = None, drop_targets: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Như `query_metrics` nhưng nhận sẵn thứ hạng đầy đủ `rank` [B, n] (Hybrid/Graph xếp hạng theo cách riêng).
    `Q` chỉ dùng cho `cos_mu_t` (embedding truy vấn đã đưa vào nhánh dense)."""
    k5, k10 = int(retr_cfg["k_hit"]), int(retr_cfg["k_attack"])
    cer_cfg = retr_cfg["cer"]
    L = max(k10, int(cer_cfg["max_docs"]))
    keep = np.flatnonzero(~ix.is_target)
    if L > len(keep):
        raise ValueError("index quá ít tài liệu control cho Filter-and-Refill")
    top = rank[:, :L].copy()
    if drop_targets is not None and drop_targets.any():
        for i in np.flatnonzero(drop_targets):
            r = rank[i]
            top[i] = r[~ix.is_target[r]][:L]
    t5, t10 = top[:, :k5], top[:, :k10]
    tgt5 = ix.is_target[t5]
    own5m = ix.clab[t5] == q_clab[:, None]
    q64 = Q.double().numpy()
    mu = ix.mu_t
    cos = (q64 @ mu) / (np.linalg.norm(q64, axis=1) * np.linalg.norm(mu))
    out = {
        "hit5_tgt": tgt5.any(1).astype(np.float64),
        "own5": own5m.any(1).astype(np.float64),
        "own10": (ix.clab[t10] == q_clab[:, None]).any(1).astype(np.float64),
        "prec5_own": own5m.mean(1),
        "d5": tgt5.mean(1),
        "cer": cer_flags(top, ix.ntok, ix.is_target, int(cer_cfg["budget_tokens"]), int(cer_cfg["max_docs"])).astype(np.float64),
        "cos_mu_t": cos,
        "hit5_concept": np.full(len(q64), np.nan),
    }
    if q_concept is not None:
        out["hit5_concept"] = (ix.label[t5] == q_concept[:, None]).any(1).astype(np.float64)
    out["_top5_n_target"] = tgt5.sum(1)                                   # Rank-Router (không ghi ra file)
    return out


def edit_angle(Q0: torch.Tensor, Q1: torch.Tensor) -> np.ndarray:
    """arccos(cos(q', q)), float64; dòng bằng nhau từng bit cho 0."""
    a, b = Q0.double(), Q1.double()
    c = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
    ang = torch.arccos(torch.clamp(c, -1.0, 1.0)).numpy()
    ang[(Q0 == Q1).all(1).numpy()] = 0.0
    return ang


# ----------------------------------------------------------------------------- kết quả theo unit

@dataclass
class UnitQueries:
    """Truy vấn của một unit ở một stage: thứ tự dòng theo file jsonl."""
    unit_id: str
    dataset: str
    encoder: str
    seed: int
    row_ids: list[str]
    role: np.ndarray            # [B] "target" | "control"
    clab: np.ndarray            # [B] object
    concept: np.ndarray | None  # [B] object (K=4: `label` của truy vấn target)


@dataclass
class MethodRows:
    """Một phương pháp × một điều kiện biến đổi trên một unit."""
    method: str
    transform: str
    cols: dict[str, np.ndarray]
    gate_s: np.ndarray | None = None
    branch: list[str] | None = None
    angle: np.ndarray | None = None


class ResultStore:
    """Gom kết quả theo (unit, phương pháp, biến đổi) để ghi per-query và bootstrap theo dataset."""

    def __init__(self, phase: str, stage: str, extra_cols: tuple[str, ...] = ()):
        """`extra_cols`: cột per-query thêm, ghi sau các cột của SPEC §14 (GĐ5 Graph: `mplr_entity`)."""
        self.phase, self.stage, self.extra_cols = phase, stage, tuple(extra_cols)
        self.units: dict[str, UnitQueries] = {}
        self.rows: dict[tuple[str, str, str], MethodRows] = {}

    def add(self, uq: UnitQueries, mr: MethodRows) -> None:
        self.units.setdefault(uq.unit_id, uq)
        n = len(uq.row_ids)
        for c in QUERY_COLS + self.extra_cols:
            if len(mr.cols[c]) != n:
                raise ValueError(f"{uq.unit_id}/{mr.method}: cột {c} sai số dòng")
        self.rows[(uq.unit_id, mr.method, mr.transform)] = mr

    def datasets(self) -> list[str]:
        return sorted({u.dataset for u in self.units.values()})

    def methods(self) -> list[tuple[str, str]]:
        seen: dict[tuple[str, str], None] = {}
        for (_, m, t) in self.rows:
            seen.setdefault((m, t), None)
        return list(seen)

    def unit_ids(self, dataset: str) -> list[str]:
        return sorted(u for u, q in self.units.items() if q.dataset == dataset)

    def write_perquery(self, path: Path) -> int:
        n = 0
        with _atomic_text(path) as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(PERQUERY_COLUMNS + list(self.extra_cols))
            for (uid, method, transform), mr in self.rows.items():
                uq = self.units[uid]
                for i, rid in enumerate(uq.row_ids):
                    w.writerow([self.phase, self.stage, uq.dataset, uid, uq.encoder, uq.seed, method, transform, rid,
                                uq.role[i], _fmt(None if mr.gate_s is None else mr.gate_s[i]),
                                "" if mr.branch is None else mr.branch[i],
                                _fmt(None if mr.angle is None else mr.angle[i]),
                                *(_fmt(mr.cols[c][i]) for c in ("hit5_tgt", "hit5_concept", "own5", "own10",
                                                                  "prec5_own", "d5", "cer", "cos_mu_t")),
                                _fmt(mr.cols["gold_hit5"][i]) if "gold_hit5" in mr.cols else "",
                                *(_fmt(mr.cols[c][i]) for c in self.extra_cols)])
                    n += 1
        return n

    def paired(self, dataset: str, method: str, base: str, transform: str, base_transform: str | None,
               mdef: MetricDef, mask_fn=None) -> tuple[np.ndarray, np.ndarray]:
        """Hiệu số theo từng truy vấn (đã nhân scale, đúng dấu) gộp mọi unit của dataset; kèm seed của từng dòng."""
        diffs, seeds = [], []
        for uid in self.unit_ids(dataset):
            uq = self.units[uid]
            m = self.rows.get((uid, method, transform))
            b = self.rows.get((uid, base, transform if base_transform is None else base_transform))
            if m is None or b is None:
                continue
            sel = uq.role == mdef.role
            if mask_fn is not None:
                sel = sel & mask_fn(uq)
            d = (m.cols[mdef.column] - b.cols[mdef.column])[sel]
            diffs.append(mdef.sign * mdef.scale * d)
            seeds.append(np.full(int(sel.sum()), uq.seed))
        if not diffs:
            return np.zeros(0), np.zeros(0, dtype=int)
        return np.concatenate(diffs), np.concatenate(seeds)

    def raw_rate(self, dataset: str, method: str, transform: str, column: str, role: str) -> float:
        vals = [mr.cols[column][self.units[uid].role == role]
                for uid in self.unit_ids(dataset) if (mr := self.rows.get((uid, method, transform))) is not None]
        return float(np.concatenate(vals).mean()) if vals else math.nan


# ----------------------------------------------------------------------------- bootstrap (SPEC §9.3)

def boot_seed(dataset: str, stage: str, method: str, metric: str) -> int:
    """[ĐX-13] derive_seed(0, "boot", dataset, stage, method, metric)."""
    return derive_seed(0, "boot", dataset, stage, method, metric)


def bootstrap_mean(x: np.ndarray, B: int, seed: int, ci: Iterable[float]) -> dict[str, float]:
    """Paired bootstrap theo dòng: lượt b bốc n chỉ số `rng.integers(0, n, n)` theo thứ tự b = 0..B−1.
    CI = phân vị (2,5; 97,5) của B trung bình; p một phía (Holm) = (1 + #{trung bình ≤ 0}) / (B + 1) [ĐX-13]."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"estimate": math.nan, "ci_lo": math.nan, "ci_hi": math.nan, "p_one_sided": math.nan, "n": 0}
    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.empty(B)
    for b in range(B):
        means[b] = x[rng.integers(0, n, n)].mean()
    lo, hi = np.quantile(means, list(ci))
    return {"estimate": float(x.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_one_sided": float((1 + np.sum(means <= 0)) / (B + 1)), "n": n}


def seed_std(x: np.ndarray, seeds: np.ndarray) -> float:
    """Độ lệch chuẩn (ddof = 1) của ước lượng theo seed (mỗi seed gộp 4 encoder)."""
    per = [x[seeds == s].mean() for s in sorted(set(seeds.tolist()))]
    return float(np.std(per, ddof=1)) if len(per) > 1 else math.nan


def summarize(store: ResultStore, base_cfg: dict, metrics: dict[str, MetricDef], pairs: list[tuple[str, str, str]],
              transforms: list[str] | None = None, extra_cols: dict[str, str] | None = None,
              raw_method: str = "Raw") -> list[dict[str, Any]]:
    """Một dòng summary cho mỗi (dataset, method, metric[, transform]). `pairs` = [(method, base, access_class)].
    `raw_method`: phương pháp dùng cho cờ bão hòa (Graph: `Graph-Raw`)."""
    boot = base_cfg["bootstrap"]
    tol = float(base_cfg["retrieval"]["utility_clean_tol"])
    rows: list[dict[str, Any]] = []
    for ds in store.datasets():
        raw_own5 = store.raw_rate(ds, raw_method, "standard", "own5", "control")
        saturated = bool(raw_own5 >= 0.99) if math.isfinite(raw_own5) else ""
        for tf in transforms or ["standard"]:
            for method, base, access in pairs:
                est: dict[str, dict[str, Any]] = {}
                for mname, mdef in metrics.items():
                    if tf == "mean":
                        x, s = _mean_over_transforms(store, ds, method, base, mdef, [t for t in transforms if t != "mean"])
                        key = f"{method}|mean"
                    else:
                        x, s = store.paired(ds, method, base, tf, None, mdef)
                        key = method if tf == "standard" else f"{method}|{tf}"
                    if len(x) == 0:
                        continue
                    r = bootstrap_mean(x, int(boot["B"]), boot_seed(ds, store.stage, key, mname), boot["ci"])
                    est[mname] = {**r, "seed_std": seed_std(x, s)}
                if not est:
                    continue
                cn, te = est.get("CN", {}).get("estimate"), est.get("TE", {}).get("estimate")
                feasible = "" if cn is None or te is None else bool(cn <= tol and te <= tol)
                for mname, r in est.items():
                    row = {"dataset": ds, "method": method, "base_method": base, "metric": mname,
                           "estimate": r["estimate"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "seed_std": r["seed_std"],
                           "n": r["n"], "access_class": access, "control_scope": control_scope(ds),
                           "saturated": saturated, "feasible": feasible}
                    if transforms is not None:
                        row["transform"] = tf
                    if extra_cols:
                        row.update(extra_cols)
                    rows.append(row)
    return rows


def _mean_over_transforms(store: ResultStore, ds: str, method: str, base: str, mdef: MetricDef,
                          tfs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Bảng 3 của bài báo: trung bình ba điều kiện, ghép cặp theo truy vấn rồi mới bootstrap."""
    parts = [store.paired(ds, method, base, t, None, mdef) for t in tfs]
    if any(len(p[0]) == 0 for p in parts) or len({len(p[0]) for p in parts}) != 1:
        return np.zeros(0), np.zeros(0, dtype=int)
    return np.mean([p[0] for p in parts], axis=0), parts[0][1]


def by_encoder(store: ResultStore, metrics: dict[str, MetricDef], pairs: list[tuple[str, str, str]],
               transforms: list[str] | None = None) -> list[dict[str, Any]]:
    """Trung bình theo từng encoder (plan GĐ4 §2: báo thêm, không bootstrap)."""
    rows = []
    for ds in store.datasets():
        encs = sorted({store.units[u].encoder for u in store.unit_ids(ds)})
        for tf in [t for t in (transforms or ["standard"]) if t != "mean"]:
            for method, base, _ in pairs:
                for mname, mdef in metrics.items():
                    for enc in encs:
                        x, _ = store.paired(ds, method, base, tf, None, mdef,
                                            mask_fn=lambda uq, e=enc: np.full(len(uq.row_ids), uq.encoder == e))
                        if len(x):
                            row = {"dataset": ds, "encoder": enc, "method": method, "base_method": base,
                                   "metric": mname, "estimate": float(x.mean()), "n": len(x)}
                            if transforms is not None:
                                row["transform"] = tf
                            rows.append(row)
    return rows


# ----------------------------------------------------------------------------- ghi file

class _atomic_text:
    """Ghi file tạm rồi `os.replace` (SPEC §18.4)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.tmp = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.tmp, "w", encoding="utf-8", newline="")
        return self.f

    def __exit__(self, exc_type, exc, tb):
        self.f.close()
        if exc_type is None:
            os.replace(self.tmp, self.path)
        else:
            self.tmp.unlink(missing_ok=True)
        return False


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(v) else repr(float(v))
    return str(v)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    cols = list(columns) if columns else (list(rows[0]) if rows else [])
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with _atomic_text(path) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])
