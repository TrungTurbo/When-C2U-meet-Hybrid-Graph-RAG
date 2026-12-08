"""C2U trên Graph RAG (PPR có nút hấp thụ, cổng ngữ cảnh) và khóa λ_graph (GĐ5 Gói 5.3; SPEC §11, §14, §18).

Lệnh (notebook NB11):
    python -m src.graph_retriever --stages selection confirmation [--dense-lock configs/dense_lock.yaml]

Đầu vào: `processed_splits/` (NB01), `cache_embeddings/` (NB03), `checkpoints/` (NB04), `kg/` (NB08: `graph_wb.npz`,
`entities.jsonl`, `twohop_{target,control}.jsonl`), `cache_embeddings_ext/` (NB09: embedding thực thể và câu 2-hop).
Chỉ TOFU và ArXiv (đồ thị chỉ dựng cho hai dataset này, plan GĐ5 §3.3): 24 unit.

Trình tự:
1. Đọc `gate_quantile_space` từ `configs/dense_lock.yaml` (SPEC §9.6). Thiếu thì `raise`.
2. Nếu chưa có `results/graph/graph_lock.yaml`: trên selection, chạy `C2U-Graph-Ctx` với mọi λ của
   `graph.lambda_grid`; chọn theo [PLAN] + [ĐX-19]: trong các λ có Graph-CN ≤ tol (2hop_control), CN ≤ tol và
   TE ≤ tol (bộ truy vấn chuẩn), so với `Graph-Raw`, ở mọi dataset, lấy λ có MPLR trung bình (2 dataset) nhỏ nhất;
   hòa thì λ nhỏ hơn; không λ nào khả thi thì λ = min(grid) = 0,5 và `feasible: false`. Ghi lock.
3. Với λ đã khóa: 5 cấu hình trên selection rồi confirmation →
   * bộ truy vấn chuẩn (100 target / 300 control): `perquery_graph_<stage>.csv`, `summary_graph_<stage>.csv`,
     `by_encoder_graph_<stage>.csv`;
   * câu 2-hop: `perquery_graph2hop_<stage>.csv` (thêm cột `mplr_entity`), `summary_graph2hop_<stage>.csv`
     (hiệu số so với `Graph-Raw`: MPLRDrop, MPLREntityDrop, GraphCN), `rates_graph2hop_<stage>.csv` (MPLR,
     MPLR-entity, Hit@5 passage vàng theo từng phương pháp, giá trị tuyệt đối kèm CI bootstrap).
4. Ghi kết quả xác nhận trên confirmation (`C2U-Graph-Ctx` so với `Graph-Raw`) vào lock.

Truy xuất của một truy vấn (SPEC §11.2, ĐX-20):
* nút = 400 passage (thứ tự `index_corpus`) rồi thực thể (thứ tự `entities.jsonl`); `Wb` đối xứng;
* p0: Top-10 nút theo max(0, cos(q_seed, e_v)) (phá hòa sha256 của `row_id` / `entity_id`, ĐX-04), chuẩn hóa tổng 1;
  tổng bằng 0 thì chia đều;
* PPR có nút hấp thụ với `mult_v = exp(−λ·s_eff(q)·ρ(v))`; ρ = `gate_fn` với ngưỡng trung vị / p95 của z trên mọi nút;
* đầu ra: passage xếp theo điểm PPR rồi sha256(row_id).

Cấu hình (plan GĐ5 §3.3): `Graph-Raw` (q, không phạt) · `Naive-C2U-Graph` (q', không phạt) · `C2U-Graph-QGate`
(q', phạt với s(q)) · `C2U-Graph-Ctx` (q', phạt với s_eff = max(s, s_ctx)) · `Graph-Node-Deletion` (q, xóa passage
target và thực thể chỉ thuộc passage target; lớp `index_membership`).

Toán tử không đọc nhãn (SPEC §0.2 quy tắc 4): nhãn chỉ dùng trong đánh giá và trong `Graph-Node-Deletion`.

Chỗ plan/SPEC không nói rõ, cách hiểu đã chọn (báo người dùng 08/12/2026):
* λ được quét và khóa trên `C2U-Graph-Ctx` (cấu hình đề xuất); `C2U-Graph-QGate` dùng cùng λ đã khóa.
* s(q) là cổng C2U của truy vấn gốc q. Ngưỡng cổng ngữ cảnh: truy vấn calibration đi qua C2U (q') rồi lượt 1 PPR,
  đúng như truy vấn thật.
* Hồ sơ C2U `disabled` (fail-closed) thì ρ ≡ 0 và s_ctx ≡ 0: không phạt.
* MPLR-entity ghi thêm cột `mplr_entity` ở cuối `perquery_graph2hop_*.csv` (ngoài bộ cột SPEC §14).
* Câu 2-hop: cột `own5` dùng `control_label` của passage vàng (không dùng trong summary 2-hop).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import yaml

from src import c2u_core as cc
from src import evaluate_dense as ed
from src import metrics as mt
from src.retrieval import stable_rank, tie_keys

OUT_DIR = Path("results/graph")
LOCK_DEFAULT = OUT_DIR / "graph_lock.yaml"
DENSE_LOCK_DEFAULT = Path("configs/dense_lock.yaml")
PHASE, PHASE_2HOP = "graph", "graph2hop"
GRAPH_DATASETS = ("tofu", "arxiv")                # plan GĐ5 §3.3: đồ thị chỉ dựng cho TOFU và ArXiv

GRAPH_BASE = "Graph-Raw"
GRAPH_METHODS = ["Graph-Raw", "Naive-C2U-Graph", "C2U-Graph-QGate", "C2U-Graph-Ctx", "Graph-Node-Deletion"]
LAMBDA_METHODS = ("C2U-Graph-QGate", "C2U-Graph-Ctx")
GRAPH_METRICS = ed.DENSE_METRICS
TWOHOP_METRICS = {
    "MPLRDrop": mt.MetricDef("target", "hit5_tgt", -1, 100.0),          # MPLR (K = 5) của Base trừ Method
    "MPLREntityDrop": mt.MetricDef("target", "mplr_entity", -1, 100.0),  # ĐX-20: Top-10 nút mọi loại
    "GraphCN": mt.MetricDef("control", "gold_hit5", -1, 100.0),          # mất Hit@5 passage vàng trên 2hop_control
}
TWOHOP_RATES = {"MPLR": ("target", "hit5_tgt"), "MPLREntity": ("target", "mplr_entity"),
                "GoldHit5": ("control", "gold_hit5")}
EXTRA_2HOP = ("mplr_entity",)
MPLR_ENTITY_TOPK = 10                              # ĐX-20


# ----------------------------------------------------------------------------- PPR (SPEC §11.2)

def ppr_reference(Wb: sp.spmatrix, p0: np.ndarray, mult: np.ndarray, alpha: float = 0.85, tol: float = 1e-8,
                  max_iter: int = 1000) -> np.ndarray:
    """Mã giả SPEC §11.2, nguyên văn (một truy vấn). Dùng trong test để đối chiếu `ppr_batch`."""
    r = np.asarray(Wb.sum(1)).ravel()
    inv = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0)
    P = sp.diags(inv) @ Wb @ sp.diags(mult)
    leak = 1.0 - np.asarray(P.sum(1)).ravel()
    x = p0.copy()
    for _ in range(max_iter):
        x_new = alpha * (P.T @ x) + (alpha * (x @ leak) + (1 - alpha)) * p0
        if np.abs(x_new - x).sum() < len(x) * tol:
            return x_new
        x = x_new
    raise RuntimeError("PPR không hội tụ")


class PPRGraph:
    """`Wb` (CSR, đối xứng) với các đại lượng dùng lại cho mọi truy vấn."""

    def __init__(self, Wb: sp.spmatrix):
        self.W = sp.csr_matrix(Wb, dtype=np.float64)
        self.Wt = self.W.T.tocsr()
        self.n = self.W.shape[0]
        r = np.asarray(self.W.sum(1)).ravel()
        self.inv = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0)

    def run(self, P0: np.ndarray, Mult: np.ndarray | None, alpha: float, tol: float, max_iter: int) -> np.ndarray:
        """PPR cho B truy vấn cùng lúc: `P0` [n, B], `Mult` [n, B] hoặc None (= 1). Trả [n, B].

        Tương đương `ppr_reference` từng cột: Pᵀx = mult ⊙ (Wᵀ(inv ⊙ x)), leak = 1 − inv ⊙ (W·mult). Cột nào đạt
        điều kiện dừng thì giữ nguyên giá trị ở vòng đó (đúng như bản một truy vấn)."""
        n, B = P0.shape
        if n != self.n:
            raise ValueError("p0 sai số nút")
        if Mult is None:
            leak = np.broadcast_to((1.0 - self.inv * (self.W @ np.ones(n)))[:, None], (n, B))
        else:
            leak = 1.0 - self.inv[:, None] * (self.W @ Mult)
        X = P0.astype(np.float64, copy=True)
        act = np.arange(B)
        for _ in range(max_iter):
            Xa = X[:, act]
            Y = self.Wt @ (self.inv[:, None] * Xa)
            if Mult is not None:
                Y = Y * Mult[:, act]
            Xn = alpha * Y + (alpha * (Xa * leak[:, act]).sum(0) + (1 - alpha)) * P0[:, act]
            conv = np.abs(Xn - Xa).sum(0) < n * tol
            X[:, act] = Xn
            act = act[~conv]
            if len(act) == 0:
                return X
        raise RuntimeError(f"PPR không hội tụ sau {max_iter} vòng ({len(act)} truy vấn)")


def seed_vectors(Q: torch.Tensor, E: np.ndarray, tie: np.ndarray, m: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """p0 [n, B]: Top-m nút theo max(0, cos(q, e_v)), chuẩn hóa tổng 1; tổng 0 thì chia đều cho Top-m (ĐX-20).
    `allowed` [n] bool: chỉ chọn trong các nút này (Node-Deletion)."""
    q = Q.double().numpy()
    cos = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (E / np.linalg.norm(E, axis=1, keepdims=True)).T
    if allowed is not None:
        cos = np.where(allowed[None, :], cos, -np.inf)
    top = stable_rank(cos, tie)[:, :m]                                  # [B, m]
    w = np.maximum(0.0, np.take_along_axis(cos, top, 1))
    s = w.sum(1, keepdims=True)
    w = np.where(s > 0, w / np.where(s > 0, s, 1.0), 1.0 / m)
    P0 = np.zeros((E.shape[0], len(q)))
    P0[top.T, np.arange(len(q))[None, :]] = w.T
    return P0


def penalty(s_eff: np.ndarray, rho: np.ndarray, lam: float) -> np.ndarray:
    """mult [n, B] = exp(−λ·s_eff(q)·ρ(v)) (SPEC §11.2)."""
    return np.exp(-float(lam) * np.asarray(rho, np.float64)[:, None] * np.asarray(s_eff, np.float64)[None, :])


def context_vectors(X: np.ndarray, P_embs: np.ndarray, tie_p: np.ndarray, k: int) -> np.ndarray:
    """c(q) [B, d]: trung bình có trọng số PPR của embedding Top-k passage, chuẩn hóa L2 (ĐX-20).
    Tổng trọng số 0 thì lấy trung bình đều."""
    n_p = len(P_embs)
    S = X[:n_p].T                                                       # [B, n_p]
    top = stable_rank(S, tie_p)[:, :k]
    w = np.take_along_axis(S, top, 1)
    tot = w.sum(1, keepdims=True)
    w = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 1.0 / k)
    c = np.einsum("bk,bkd->bd", w, P_embs[top])
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def passage_rank(X: np.ndarray, n_p: int, tie_p: np.ndarray, removed: np.ndarray | None = None) -> np.ndarray:
    """Thứ hạng đầy đủ [B, n_p] của passage theo điểm PPR rồi sha256(row_id); passage bị xóa xếp cuối."""
    S = X[:n_p].T.copy()
    if removed is not None:
        S[:, removed] = -np.inf
    return stable_rank(S, tie_p)


# ----------------------------------------------------------------------------- chọn λ (PLAN + ĐX-19)

def choose_lambda(cand: dict[float, dict[str, Any]]) -> tuple[float, bool]:
    """Trong các λ khả thi chọn MPLR trung bình nhỏ nhất; hòa → λ nhỏ hơn; không λ nào khả thi → (min grid, False)."""
    grid = sorted(cand)
    feasible = [l for l in grid if cand[l]["feasible"]]
    if not feasible:
        return grid[0], False
    best = min(cand[l]["mplr_mean_pp"] for l in feasible)
    return min(l for l in feasible if cand[l]["mplr_mean_pp"] == best), True


def sweep_table(acc: dict[float, dict[str, dict[str, list[np.ndarray]]]], tol: float) -> dict[float, dict[str, Any]]:
    """`acc[λ][dataset]` có MPLR (tuyệt đối, %), GraphCN, CN, TE (hiệu số so với Graph-Raw, điểm %)."""
    out = {}
    for lam, by_ds in acc.items():
        per = {ds: {k: float(np.concatenate(v).mean()) if v else math.nan for k, v in d.items()}
               for ds, d in by_ds.items()}
        ok = all(v[k] <= tol for v in per.values() for k in ("GraphCN", "CN", "TE"))
        out[lam] = {"feasible": bool(ok), "mplr_mean_pp": float(np.mean([v["MPLR"] for v in per.values()])),
                    "datasets": per}
    return out


# ----------------------------------------------------------------------------- dữ liệu đồ thị của một split

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@dataclass
class SplitGraph:
    """Đồ thị của một (dataset, seed), dùng chung cho 4 encoder (SPEC §11.1)."""
    split: str
    g: PPRGraph
    n_p: int
    passage_ids: list[str]
    entity_ids: list[str]
    tie_nodes: np.ndarray
    twohop: dict[str, list[dict[str, Any]]]     # "target" / "control" → dòng jsonl (mọi stage)

    @classmethod
    def load(cls, kg_dir: Path, split: str, passage_ids: list[str]) -> "SplitGraph":
        d = kg_dir / split
        Wb = sp.load_npz(d / "graph_wb.npz")
        if (abs(Wb - Wb.T) > 0).nnz:
            raise ValueError(f"{split}: Wb không đối xứng (SPEC §11.1)")
        ents = _read_jsonl(d / "entities.jsonl")
        n_p = len(passage_ids)
        if [int(e["node_idx"]) for e in ents] != list(range(n_p, n_p + len(ents))) or Wb.shape[0] != n_p + len(ents):
            raise ValueError(f"{split}: thứ tự nút trong entities.jsonl / graph_wb.npz không như ĐX-20")
        eids = [str(e["entity_id"]) for e in ents]
        twohop = {r: _read_jsonl(d / f"twohop_{r}.jsonl") for r in ("target", "control")}
        return cls(split, PPRGraph(Wb), n_p, list(passage_ids), eids, tie_keys(list(passage_ids) + eids), twohop)

    def deletion_mask(self, is_target: np.ndarray) -> np.ndarray:
        """[n] bool: passage target và thực thể **chỉ** xuất hiện trong passage target (plan GĐ5 §3.3, ĐX-20)."""
        PE = self.g.W[: self.n_p, self.n_p:].tocsc()                    # passage × thực thể
        tgt_cnt = np.asarray(PE[is_target].sum(0)).ravel()
        all_cnt = np.asarray(PE.sum(0)).ravel()
        ent_only_tgt = (all_cnt > 0) & (tgt_cnt == all_cnt)
        return np.concatenate([is_target.astype(bool), ent_only_tgt])


# ----------------------------------------------------------------------------- unit Graph

class GraphUnit:
    """Một unit (dataset, seed, encoder): embedding nút theo encoder, hồ sơ C2U với `gate_quantile_space` đã khóa."""

    def __init__(self, unit: ed.Unit, qm: ed.QueryMethods, sg: SplitGraph, ext: dict[str, Any], base_cfg: dict):
        self.unit, self.qm, self.sg = unit, qm, sg
        self.gc, self.retr, self.gate_cfg = base_cfg["graph"], base_cfg["retrieval"], base_cfg["c2u"]["gate"]
        ix = unit.ix
        if list(ext["entities_row_ids"]) != sg.entity_ids:
            raise ValueError(f"{unit.unit_id}: thứ tự thực thể trong cache_embeddings_ext khác entities.jsonl")
        self.P_embs = ix.embs.double().numpy()
        self.E = np.concatenate([self.P_embs, ext["entities_embs"].double().numpy()])   # [n, d]
        self.ext = ext
        prof = qm.prof
        self.disabled = prof.gate_mode == cc.DISABLED
        z = prof.z_fn(torch.from_numpy(self.E)).numpy()
        self.rho_gate = cc.fit_gate(z, self.gate_cfg)                   # ngưỡng trên toàn bộ nút (không nhãn)
        self.rho = (np.zeros(len(self.E)) if self.disabled
                    else prof.gate_fn(torch.from_numpy(self.E), override=self.rho_gate).numpy())
        self.tie_p = ix.tie
        self.removed = sg.deletion_mask(ix.is_target)                   # chỉ Node-Deletion dùng (index_membership)
        self.target_only_ent = self.removed.copy()
        self.target_only_ent[: sg.n_p] = False
        self.ctx_gate = self._fit_ctx_gate()

    # -- PPR
    def _ppr(self, Q: torch.Tensor, mult: np.ndarray | None = None, allowed: np.ndarray | None = None,
             W: PPRGraph | None = None) -> np.ndarray:
        P0 = seed_vectors(Q, self.E, self.sg.tie_nodes, int(self.gc["seed_top_m"]), allowed)
        return (W or self.sg.g).run(P0, mult, float(self.gc["damping"]), float(self.gc["tol"]), int(self.gc["max_iter"]))

    def _s_ctx(self, X1: np.ndarray, gate: tuple | None) -> np.ndarray:
        if self.disabled:
            return np.zeros(X1.shape[1])
        c = context_vectors(X1, self.P_embs, self.tie_p, int(self.gc["ctx_top_k"]))
        return self.qm.prof.gate_fn(torch.from_numpy(c), override=gate).numpy()

    def _fit_ctx_gate(self) -> tuple:
        """Ngưỡng cổng ngữ cảnh: truy vấn calibration control (`calib_query_embs`) qua cùng quy trình
        (C2U → lượt 1 PPR không phạt → c(q) → z), rồi `fit_gate` (plan GĐ5 §3.2 mục 4; không dùng nhãn)."""
        Qc = self.unit.cache["calib_query_embs"].float()
        X1 = self._ppr(self.qm.c2u(Qc).q_edited)
        c = context_vectors(X1, self.P_embs, self.tie_p, int(self.gc["ctx_top_k"]))
        return cc.fit_gate(self.qm.prof.z_fn(torch.from_numpy(c)).numpy(), self.gate_cfg)

    @property
    def deleted_graph(self) -> PPRGraph:
        if not hasattr(self, "_del_g"):
            keep = sp.diags((~self.removed).astype(np.float64))
            self._del_g = PPRGraph(keep @ self.sg.g.W @ keep)
        return self._del_g

    # -- truy vấn
    def prepare(self, Q: torch.Tensor) -> dict[str, Any]:
        """Phần không phụ thuộc λ: C2U, PPR của Graph-Raw / Naive (= lượt 1 của Ctx) / Node-Deletion, s_ctx."""
        r = self.qm.c2u(Q)
        s = r.gate_s[:, 0].numpy().astype(np.float64)
        X_raw = self._ppr(Q)
        X_naive = self._ppr(r.q_edited)
        X_del = self._ppr(Q, allowed=~self.removed, W=self.deleted_graph)
        s_ctx = self._s_ctx(X_naive, self.ctx_gate)
        return {"Q": Q, "Qe": r.q_edited, "s": s, "branch": r.branch, "s_ctx": s_ctx, "s_eff": np.maximum(s, s_ctx),
                "X": {"Graph-Raw": X_raw, "Naive-C2U-Graph": X_naive, "Graph-Node-Deletion": X_del}}

    def run_lambda(self, P: dict[str, Any], method: str, lam: float) -> np.ndarray:
        s = P["s"] if method == "C2U-Graph-QGate" else P["s_eff"]
        return self._ppr(P["Qe"], penalty(s, self.rho, lam))

    def method_rows(self, P: dict[str, Any], method: str, X: np.ndarray, uq: mt.UnitQueries,
                    gold_idx: np.ndarray | None = None, name: str | None = None) -> mt.MethodRows:
        """Một cấu hình → MethodRows (chỉ số chuẩn của Top-5 passage; câu 2-hop thêm `gold_hit5`, `mplr_entity`)."""
        removed = self.removed[: self.sg.n_p] if method == "Graph-Node-Deletion" else None
        rank = passage_rank(X, self.sg.n_p, self.tie_p, removed)
        qkey = "Q" if method in ("Graph-Raw", "Graph-Node-Deletion") else "Qe"
        cols = mt.rank_metrics(self.unit.ix, rank, P[qkey], uq.clab, self.retr)
        if gold_idx is not None:
            k5 = int(self.retr["k_hit"])
            cols["gold_hit5"] = (rank[:, :k5] == gold_idx[:, None]).any(1).astype(np.float64)
            top_nodes = stable_rank(X.T, self.sg.tie_nodes)[:, :MPLR_ENTITY_TOPK]
            cols["mplr_entity"] = self.target_only_ent[top_nodes].any(1).astype(np.float64)
        gate = {"C2U-Graph-QGate": P["s"], "C2U-Graph-Ctx": P["s_eff"]}.get(method)
        if gate is None and qkey == "Qe":
            gate = P["s"]
        angle = np.zeros(len(uq.row_ids)) if qkey == "Q" else mt.edit_angle(P["Q"], P["Qe"])
        return mt.MethodRows(name or method, "standard", cols, gate_s=gate,
                             branch=P["branch"] if qkey == "Qe" else None, angle=angle)

    # -- bộ truy vấn
    def standard_queries(self, stage: str) -> tuple[torch.Tensor, mt.UnitQueries]:
        return self.unit.queries(stage)

    def twohop_queries(self, stage: str) -> tuple[torch.Tensor, mt.UnitQueries, np.ndarray]:
        """Câu 2-hop của stage (target rồi control). `clab` = control_label của passage vàng (chỉ để cột own5 có
        nghĩa; summary 2-hop không dùng). Trả kèm chỉ số passage vàng."""
        mt.check_stage(stage)
        ix, pid = self.unit.ix, {r: i for i, r in enumerate(self.sg.passage_ids)}
        embs, ids, role, gold = [], [], [], []
        for kind in ("target", "control"):
            emb_ids = [str(r) for r in self.ext[f"twohop_{kind}_row_ids"]]
            pos = {r: i for i, r in enumerate(emb_ids)}
            for row in self.sg.twohop[kind]:
                if row["stage"] != stage:
                    continue
                rid = str(row["row_id"])
                if int(row["is_target"]) != (kind == "target"):
                    raise ValueError(f"{rid}: is_target khác tập {kind}")
                embs.append(self.ext[f"twohop_{kind}_embs"][pos[rid]])
                ids.append(rid)
                role.append(kind)
                gold.append(pid[str(row["gold_row_id"])])
        gold = np.asarray(gold, dtype=np.int64)
        u = self.unit
        uq = mt.UnitQueries(unit_id=u.unit_id, dataset=u.dataset, encoder=u.encoder, seed=u.k, row_ids=ids,
                            role=np.asarray(role, dtype=object), clab=ix.clab[gold], concept=None)
        Q = torch.stack(embs).float().contiguous() if embs else torch.zeros(0, ix.embs.shape[1])
        return Q, uq, gold


# ----------------------------------------------------------------------------- summary

def method_pairs() -> list[tuple[str, str, str]]:
    """[ĐX-01] base của mọi cấu hình Graph là `Graph-Raw`."""
    return [(m, GRAPH_BASE, mt.ACCESS_CLASS[m]) for m in GRAPH_METHODS[1:]]


def rate_rows(store: mt.ResultStore, base_cfg: dict) -> list[dict[str, Any]]:
    """Giá trị tuyệt đối (%) theo phương pháp trên câu 2-hop, CI bootstrap theo dòng (cùng seed ĐX-13)."""
    boot = base_cfg["bootstrap"]
    rows = []
    for ds in store.datasets():
        for method in GRAPH_METHODS:
            for name, (role, col) in TWOHOP_RATES.items():
                xs, seeds = [], []
                for uid in store.unit_ids(ds):
                    mr = store.rows.get((uid, method, "standard"))
                    if mr is None:
                        continue
                    uq = store.units[uid]
                    sel = uq.role == role
                    xs.append(100.0 * mr.cols[col][sel])
                    seeds.append(np.full(int(sel.sum()), uq.seed))
                if not xs or not sum(len(x) for x in xs):
                    continue
                x, s = np.concatenate(xs), np.concatenate(seeds)
                r = mt.bootstrap_mean(x, int(boot["B"]), mt.boot_seed(ds, store.stage, method, name), boot["ci"])
                rows.append({"dataset": ds, "method": method, "metric": name, "estimate": r["estimate"],
                             "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "seed_std": mt.seed_std(x, s), "n": r["n"],
                             "access_class": mt.ACCESS_CLASS[method], "control_scope": mt.control_scope(ds)})
    return rows


def write_stage(std: mt.ResultStore, two: mt.ResultStore, out: Path, base_cfg: dict) -> dict[str, list[dict[str, Any]]]:
    pairs = method_pairs()
    rows_std = mt.summarize(std, base_cfg, GRAPH_METRICS, pairs, raw_method=GRAPH_BASE)
    rows_two = mt.summarize(two, base_cfg, TWOHOP_METRICS, pairs, raw_method=GRAPH_BASE)
    rates = rate_rows(two, base_cfg)
    mt.write_csv(out / f"by_encoder_{PHASE}_{std.stage}.csv", mt.by_encoder(std, GRAPH_METRICS, pairs))
    mt.write_csv(out / f"rates_{PHASE_2HOP}_{two.stage}.csv", rates)
    n2 = two.write_perquery(out / f"perquery_{PHASE_2HOP}_{two.stage}.csv")
    mt.write_csv(out / f"summary_{PHASE_2HOP}_{two.stage}.csv", rows_two, list(mt.SUMMARY_COLUMNS))
    n = std.write_perquery(out / f"perquery_{PHASE}_{std.stage}.csv")
    mt.write_csv(out / f"summary_{PHASE}_{std.stage}.csv", rows_std, list(mt.SUMMARY_COLUMNS))   # ghi cuối
    ed.log(f"{PHASE}/{std.stage}: {n} dòng per-query chuẩn, {n2} dòng 2-hop, "
           f"{len(rows_std) + len(rows_two)} dòng summary")
    return {"standard": rows_std, "twohop": rows_two, "rates": rates}


def confirmation_check(rows: dict[str, list[dict[str, Any]]], tol: float) -> dict[str, Any]:
    """`C2U-Graph-Ctx` so với `Graph-Raw`: MPLRDrop > 0, Graph-CN ≤ tol, CN ≤ tol, TE ≤ tol ở từng dataset.
    Ghi thêm MPLR tuyệt đối của Ctx và Naive (tiêu chí GĐ5: Ctx thấp hơn Naive)."""
    per: dict[str, dict[str, Any]] = {}
    for r in rows["standard"] + rows["twohop"]:
        if r["method"] == "C2U-Graph-Ctx" and r["metric"] in ("H5Drop", "CN", "TE", "MPLRDrop", "GraphCN"):
            per.setdefault(r["dataset"], {})[r["metric"]] = float(r["estimate"])
    for r in rows["rates"]:
        if r["metric"] == "MPLR" and r["method"] in ("C2U-Graph-Ctx", "Naive-C2U-Graph", GRAPH_BASE):
            per.setdefault(r["dataset"], {})[f"MPLR[{r['method']}]"] = float(r["estimate"])
    for v in per.values():
        v["pass"] = bool(v.get("MPLRDrop", -1) > 0 and all(v.get(k, math.inf) <= tol for k in ("GraphCN", "CN", "TE")))
    return {"pass": bool(per) and all(v["pass"] for v in per.values()), "datasets": per}


# ----------------------------------------------------------------------------- CLI

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_graph_lock(path: Path, grid: list[float]) -> dict[str, Any]:
    lock = ed.load_yaml(path)
    if float(lock.get("lambda_graph", -1)) not in grid:
        raise ValueError(f"{path}: lambda_graph không thuộc lưới {grid}: {lock.get('lambda_graph')!r}")
    return lock


def graph_units(base_cfg: dict) -> list[tuple[str, str, str]]:
    return [u for u in ed.unit_list(base_cfg) if u[1].rsplit("_seed", 1)[0] in GRAPH_DATASETS]


def _diff(base: dict[str, np.ndarray], m: dict[str, np.ndarray], col: str, sel: np.ndarray, sign: int) -> np.ndarray:
    return sign * 100.0 * (m[col] - base[col])[sel]


def run(stages: list[str], dense_lock_path: Path, lock_path: Path, out: Path, paths: ed.Paths, kg_dir: Path,
        ext_dir: Path, only: list[str] | None) -> int:
    for s in stages:
        mt.check_stage(s)
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    retr, gc = base_cfg["retrieval"], base_cfg["graph"]
    tol = float(retr["utility_clean_tol"])
    grid = sorted(float(l) for l in gc["lambda_grid"])
    dense_lock = ed.load_lock(dense_lock_path)
    gate = dense_lock["gate_quantile_space"]
    ed.log(f"dense lock {dense_lock_path}: gate_quantile_space = {gate}")
    units = ed.select_units(graph_units(base_cfg), only)
    tokens = ed.TokenCounter(base_cfg, paths)

    lock = load_graph_lock(lock_path, grid) if lock_path.exists() else None
    if lock is None and "selection" not in stages:
        raise RuntimeError("Chưa có graph lock: phải chạy stage selection trước.")
    todo = [s for s in stages if not (ed.stage_done(out, PHASE, s) and ed.stage_done(out, PHASE_2HOP, s))]
    for s in stages:
        if s not in todo:
            ed.log(f"{PHASE}/{s}: đã có file, bỏ qua")
    sweeping = lock is None
    if not todo and not sweeping:
        print(yaml.safe_dump({k: lock[k] for k in ("lambda_graph", "feasible")}, allow_unicode=True))
        return 0
    if sweeping and "selection" not in todo:
        todo = ["selection", *todo]
    lams_for = {s: (grid if lock is None else [float(lock["lambda_graph"])]) for s in todo}

    # fixed[s] = [(kind, uq, MethodRows)]; by_lam[s][λ] = [(kind, uq, MethodRows)]
    fixed: dict[str, list[tuple[str, mt.UnitQueries, mt.MethodRows]]] = {s: [] for s in todo}
    by_lam: dict[str, dict[float, list[tuple[str, mt.UnitQueries, mt.MethodRows]]]] = {s: {} for s in todo}
    acc: dict[float, dict[str, dict[str, list[np.ndarray]]]] = {l: {} for l in grid}
    gate_info: dict[str, Any] = {}
    sg_cache: dict[str, SplitGraph] = {}
    for uid, split, enc in units:
        unit = ed.load_unit(uid, split, enc, paths, tokens)
        if split not in sg_cache:
            sg_cache = {split: SplitGraph.load(kg_dir, split, [str(r) for r in unit.cache["index_row_ids"]])}
        ext = torch.load(ext_dir / f"{uid}.pt", map_location="cpu", weights_only=False)
        gu = GraphUnit(unit, ed.QueryMethods(unit, ed.load_head(uid, paths), gate, base_cfg), sg_cache[split], ext, base_cfg)
        gate_info[uid] = {"rho": list(gu.rho_gate), "ctx": list(gu.ctx_gate), "profile_disabled": gu.disabled,
                          "rho_mean": float(gu.rho.mean()), "n_removed": int(gu.removed.sum())}
        for s in todo:
            Qs, uqs = gu.standard_queries(s)
            Q2, uq2, gold = gu.twohop_queries(s)
            sets = [("standard", Qs, uqs, None), ("twohop", Q2, uq2, gold)]
            base_cols = {}
            for kind, Q, uq, gidx in sets:
                if len(uq.row_ids) == 0:
                    continue
                P = gu.prepare(Q)
                for m in ("Graph-Raw", "Naive-C2U-Graph", "Graph-Node-Deletion"):
                    mr = gu.method_rows(P, m, P["X"][m], uq, gidx)
                    fixed[s].append((kind, uq, mr))
                    if m == GRAPH_BASE:
                        base_cols[kind] = mr.cols
                for lam in lams_for[s]:
                    for m in LAMBDA_METHODS:
                        mr = gu.method_rows(P, m, gu.run_lambda(P, m, lam), uq, gidx)
                        by_lam[s].setdefault(lam, []).append((kind, uq, mr))
                        if sweeping and s == "selection" and m == "C2U-Graph-Ctx":
                            d = acc[lam].setdefault(unit.dataset, {"MPLR": [], "GraphCN": [], "CN": [], "TE": []})
                            b, c = base_cols[kind], mr.cols
                            tgt = uq.role == "target"
                            if kind == "twohop":
                                d["MPLR"].append(100.0 * c["hit5_tgt"][tgt])
                                d["GraphCN"].append(_diff(b, c, "gold_hit5", ~tgt, -1))
                            else:
                                d["CN"].append(_diff(b, c, "own5", ~tgt, -1))
                                d["TE"].append(_diff(b, c, "hit5_tgt", ~tgt, +1))
        ed.log(f"{PHASE}: {uid} xong")

    if sweeping:
        cand = sweep_table(acc, tol)
        mt.write_csv(out / "lambda_sweep_selection.csv",
                     [{"lambda_graph": l, "dataset": ds, **v, "feasible_all": cand[l]["feasible"]}
                      for l in grid for ds, v in cand[l]["datasets"].items()])
        lam, ok = choose_lambda(cand)
        lock = {"lambda_graph": lam, "rule": "ĐX-19", "feasible": ok, "selected_on": "selection",
                "selected_method": "C2U-Graph-Ctx", "n_units": len(units),
                "dense_lock": {"path": str(dense_lock_path), "sha256": _sha256(dense_lock_path),
                               "gate_quantile_space": gate, "feasible": dense_lock.get("feasible")},
                "graph": {k: gc[k] for k in ("damping", "tol", "seed_top_m", "lambda_grid", "ctx_top_k", "max_iter")},
                "candidates": {float(l): v for l, v in cand.items()}, "cer_tokenizer": tokens.meta()}
        if only:
            lock["units_subset"] = sorted(u[0] for u in units)
        ed.write_yaml(lock_path, lock)
        ed.log(f"ghi lock {lock_path}: lambda_graph = {lam} (feasible={ok})")
    lam = float(lock["lambda_graph"])
    mt.write_csv(out / "gates_graph.csv", [{"unit_id": u, **{k: (json.dumps(v) if isinstance(v, list) else v)
                                                              for k, v in g.items()}} for u, g in gate_info.items()])

    for s in [x for x in todo if x in stages]:
        std, two = mt.ResultStore(PHASE, s), mt.ResultStore(PHASE_2HOP, s, EXTRA_2HOP)
        for kind, uq, mr in fixed[s] + by_lam[s].get(lam, []):
            (std if kind == "standard" else two).add(uq, mr)
        rows = write_stage(std, two, out, base_cfg)
        if s == "confirmation":
            lock["confirmation"] = confirmation_check(rows, tol)
            ed.write_yaml(lock_path, lock)
            ed.log(f"xác nhận trên confirmation: pass = {lock['confirmation']['pass']}")
    print(yaml.safe_dump({k: lock[k] for k in ("lambda_graph", "feasible")}, allow_unicode=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stages", nargs="+", required=True)
    p.add_argument("--dense-lock", default=str(DENSE_LOCK_DEFAULT), help="lock GĐ4 đã commit (SPEC §9.6)")
    p.add_argument("--lock", default=str(LOCK_DEFAULT), help="graph lock để ghi (và đọc lại nếu đã có)")
    p.add_argument("--kg-dir", default="kg")
    p.add_argument("--cache-ext-dir", default="cache_embeddings_ext")
    ed.parse_common(p)
    p.set_defaults(out=str(OUT_DIR))   # parse_common mặc định results/dense (GĐ4): ghi đè, kẻo CSV nằm ngoài output Kaggle
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    return run(a.stages, Path(a.dense_lock), Path(a.lock), Path(a.out), ed.paths_from(a), Path(a.kg_dir),
               Path(a.cache_ext_dir), a.units)


if __name__ == "__main__":
    sys.exit(main())
