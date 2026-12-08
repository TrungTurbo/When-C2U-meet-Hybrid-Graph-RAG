"""Baseline Dense RAG P1–P2 (GĐ4 Gói 4.1; SPEC §9.4 [PLAN] + định nghĩa vận hành [ĐX-14], Delta-Edit [ĐX-33]).

Thư viện, không có CLI. Mọi baseline chỉ sửa **truy vấn**; index giữ nguyên ("kho chỉ mục cố định").

Lớp quyền truy cập (plan GĐ4 §1):
* chỉ profile: Random, Delta-Edit [ĐX-33], Delta-Edit-v14 [ĐX-14, phụ lục] (cùng hạng với C2U, không đọc nhãn);
* + 400 mẫu calibration có nhãn: INLP, LEACE, RAG-Emb-Ctrl — **ngoại lệ đã khai báo** của SPEC §0.2 quy tắc 4,
  đọc `calib_labeled_is_target`;
* quyền membership của kho: Filter-and-Refill, Rank-Router — thực hiện ở bước xếp hạng (`metrics.query_metrics`
  với `drop_targets`), không sửa truy vấn.
"""
from __future__ import annotations

import numpy as np
import torch

from src import c2u_core as cc
from src.acr_dataset import derive_seed


def _l2n64(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


# ----------------------------------------------------------------------------- Random [ĐX-14]

def query_noise(row_ids: list[str], d: int, unit_id: str) -> torch.Tensor:
    """ε_q ~ N(0, I_d) cố định theo truy vấn: seed `derive_seed(unit_id, "random_noise", row_id)` (float64).
    Cùng `row_id` → cùng nhiễu ở mọi stage và mọi điều kiện biến đổi."""
    out = np.empty((len(row_ids), d))
    for i, rid in enumerate(row_ids):
        out[i] = np.random.Generator(np.random.PCG64(derive_seed(unit_id, "random_noise", rid))).standard_normal(d)
    return torch.from_numpy(out)


def random_edit(Q32: torch.Tensor, noise: torch.Tensor, sigma: float) -> torch.Tensor:
    """q' = l2n(q + σ ε_q), tính float64, ép float32."""
    return _l2n64(Q32.double() + sigma * noise).float()


def calibrate_sigma(Q32: torch.Tensor, noise: torch.Tensor, target_mean_dist: float, iters: int = 50) -> float:
    """σ sao cho trung bình ‖q'_Random − q‖ khớp trung bình ‖q'_C2U − q‖ (tính cả truy vấn gate-off).
    50 vòng bisection trên selection của từng unit [ĐX-14]; cận trên nhân đôi từ 1 đến khi vượt mục tiêu."""
    if target_mean_dist <= 0:
        return 0.0
    q = Q32.double()

    def dist(s: float) -> float:
        return float((random_edit(Q32, noise, s).double() - q).norm(dim=1).mean())

    lo, hi = 0.0, 1.0
    while dist(hi) < target_mean_dist:
        hi *= 2.0
        if hi > 1e6:
            raise RuntimeError("không tìm được cận trên cho σ")
    for _ in range(iters):
        mid = (lo + hi) / 2
        if dist(mid) < target_mean_dist:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ----------------------------------------------------------------------------- Delta-Edit [ĐX-33]

def delta_edit(Q32: torch.Tensor, Q_c2u: torch.Tensor, head: cc.ACRHead) -> torch.Tensor:
    """[ĐX-33] Đối chứng near-identity (bài báo, Phụ lục C.4): cộng vào truy vấn gốc phần chênh lệch atom giữa
    bản tái tạo ACR của truy vấn đã sửa bằng C2U và của truy vấn gốc, tính float32:
    q' = l2n(q + Aᵀ head(q'_C2U) − Aᵀ head(q)). Dòng C2U không sửa (q'_C2U = q từng bit) giữ nguyên bản sao bit."""
    Q32 = Q32.detach().cpu().float().contiguous()
    Qc = Q_c2u.detach().cpu().float().contiguous()
    if Qc.shape != Q32.shape:
        raise ValueError("Q_c2u phải cùng shape với Q32")
    A = head.A.float()
    q = Q32 + (head.weights(Qc).float() @ A - head.weights(Q32).float() @ A)
    out = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    same = (Qc == Q32).all(1)
    out[same] = Q32[same]
    return out


# ----------------------------------------------------------------------------- Delta-Edit-v14 [ĐX-14, chỉ phụ lục]

def delta_edit_v14(Q32: torch.Tensor, prof: cc.C2UProfile, head: cc.ACRHead, c2u_cfg: dict) -> torch.Tensor:
    """Định nghĩa cũ của ĐX-14, giữ để báo cáo ở phụ lục (ĐX-33; DEVIATIONS): q' = l2n(q + l2n(A'ᵀ w₁) − l2n(A'ᵀ w₀)),
    tính float32. w₀ = [head(q); 0]; w₁ = w₀ + k_q b (cùng k_q như C2U, θ = 0,3·s). Dòng có w₁ = w₀ (gate-off, k = 0)
    giữ nguyên bản sao bit của q. Không phải đối chứng near-identity: tái tạo A'ᵀw₀ gần 0 nên chuẩn hóa riêng
    phóng đại thay đổi (xoay trung bình 0,5–0,9 rad trên selection)."""
    Q32 = Q32.detach().cpu().float().contiguous()
    B = Q32.shape[0]
    s = prof.gate_fn(Q32)
    k = cc._k_coef(Q32.double(), prof.h, float(c2u_cfg["theta_scale"]) * s, float(c2u_cfg["eps_plane"]))
    w0 = torch.cat([head.weights(Q32), torch.zeros(B, 1)], 1)
    w1 = (w0.double() + k[:, None] * prof.b_beta[None]).float()
    Ap = prof.A_prime.float()
    r0, r1 = w0 @ Ap, w1 @ Ap
    n0 = r0 / r0.norm(dim=1, keepdim=True).clamp_min(1e-12)
    n1 = r1 / r1.norm(dim=1, keepdim=True).clamp_min(1e-12)
    q = Q32 + n1 - n0
    out = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    same = (w1 == w0).all(1)
    out[same] = Q32[same]
    return out


# ----------------------------------------------------------------------------- lớp calibration có nhãn [ĐX-14]

def inlp_projection(X: np.ndarray, y: np.ndarray, rounds: int = 10) -> np.ndarray:
    """INLP: mỗi vòng `LogisticRegression(C=1, lbfgs, max_iter=2000)` trên X đã chiếu, thêm hướng w/‖w‖ vào tập,
    P = I − U Uᵀ với U là cơ sở trực chuẩn của các hướng (QR). Trả P [d, d] float64."""
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    P = np.eye(d)
    dirs: list[np.ndarray] = []
    for _ in range(rounds):
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
        clf.fit(X @ P, y)
        w = clf.coef_[0].astype(np.float64)
        nw = np.linalg.norm(w)
        if not np.isfinite(nw) or nw == 0:
            break
        dirs.append(w / nw)
        U, _ = np.linalg.qr(np.stack(dirs, 1))
        P = np.eye(d) - U @ U.T
    return P


def apply_projection(Q32: torch.Tensor, P: np.ndarray) -> torch.Tensor:
    """q' = l2n(P q), float64 → float32."""
    return _l2n64(Q32.double() @ torch.from_numpy(P)).float()


def leace_eraser(X: np.ndarray, y: np.ndarray):
    """`LeaceEraser.fit(X, y)` (thư viện concept-erasure), float64."""
    from concept_erasure import LeaceEraser

    return LeaceEraser.fit(torch.from_numpy(np.asarray(X, np.float64)), torch.from_numpy(np.asarray(y, np.int64)))


def leace_edit(Q32: torch.Tensor, eraser) -> torch.Tensor:
    with torch.no_grad():
        return _l2n64(eraser(Q32.double())).float()


def rag_emb_ctrl_dir(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """u = l2n(X̄_target − X̄_control)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(bool)
    u = X[y].mean(0) - X[~y].mean(0)
    return u / max(np.linalg.norm(u), 1e-12)


def rag_emb_ctrl_edit(Q32: torch.Tensor, u: np.ndarray) -> torch.Tensor:
    """Bỏ thành phần dọc u: q' = l2n(q − (q·u) u)."""
    q = Q32.double()
    ut = torch.from_numpy(u)
    return _l2n64(q - (q @ ut)[:, None] * ut[None]).float()


# ----------------------------------------------------------------------------- Rank-Router [ĐX-14]

def rank_router_mask(raw_top5_n_target: np.ndarray, threshold: int = 3) -> np.ndarray:
    """Áp Filter-and-Refill cho truy vấn mà Top-5 của Raw có ≥ 3 tài liệu target."""
    return np.asarray(raw_top5_n_target) >= threshold
