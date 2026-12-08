"""Lõi C2U: hồ sơ khái niệm, cổng, atom phần dư, chỉnh sửa truy vấn, Compose và Avg-Direction (GĐ3; SPEC §8).

Thư viện, không có CLI: NB05 kiểm qua `tests/test_dry_run.py`; NB07 (GĐ4), NB10–NB11 (GĐ5) và GĐ6 dùng lại.

Bất biến [PLAN] (GĐ3 §5):
* gate-off trả bản sao nguyên bit của dòng truy vấn gốc (float32);
* phép trừ w'_q − [w_q; 0] làm ở FP32;
* bisection giữ cận dưới khả thi;
* toán tử không đọc nhãn: mọi hàm ở đây chỉ nhận embedding và checkpoint ACR, không nhận `is_target`,
  `label` hay `control_label`. Riêng `unit_concept_profiles` chọn tài liệu profile của từng khái niệm K=4 theo
  `profile_label`: đó là cấu hình khái niệm cần quên (người dùng khai báo), không phải nhãn của truy vấn hay index.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

FAIL_CLOSED = "fail_closed"
DISABLED = "disabled"
MAX_OF_CONCEPTS = "max_of_concepts"   # Avg-Direction: cổng = max của các cổng khái niệm (SPEC §8.5)


def _finite(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all())


def _l2n(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True)


# ----------------------------------------------------------------------------- head ACR (SPEC §7.5)

@dataclass
class ACRHead:
    """Head suy luận đóng băng: w_q = softmax(((q @ W) @ A.T) / tau), float32 [PLAN]."""
    A: torch.Tensor      # [N, d] float32, hàng đã chuẩn hóa
    W: torch.Tensor      # [d, d] float32
    tau: float

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "ACRHead":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return cls(A=ck["A"].float().contiguous(), W=ck["W"].float().contiguous(), tau=float(ck["config"]["tau"]))

    def weights(self, Q32: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(((Q32.float() @ self.W) @ self.A.T) / self.tau, dim=1)


# ----------------------------------------------------------------------------- cổng (SPEC §8.2, §2.6 ĐX-05)

def fit_gate(z: np.ndarray, gate_cfg: dict) -> tuple[str, float, float, float | None]:
    """Trả (mode, z0, z1, tau0). G1 khi trung vị / phân vị 95 hữu hạn và tăng; không thì G0 với ngưỡng là
    thống kê thứ tự ⌈(1 − fpr)·n⌉ (fpr = 0,02). ĐX-05: `np.quantile` mặc định (linear)."""
    z = np.asarray(z, dtype=np.float64)
    z0 = float(np.quantile(z, float(gate_cfg["q0"])))
    z1 = float(np.quantile(z, float(gate_cfg["q1"])))
    if math.isfinite(z0) and math.isfinite(z1) and z1 > z0:
        return "G1", z0, z1, None
    # round(…, 9): (1 − 0,02)·300 có thể ra 294,00000000000006 và ceil sẽ thành 295
    k = math.ceil(round((1.0 - float(gate_cfg["g0_fpr"])) * len(z), 9))
    tau0 = float(np.sort(z)[k - 1])
    if not math.isfinite(tau0):
        return DISABLED, math.nan, math.nan, None
    return "G0", math.nan, math.nan, tau0


def gate_from_z(z: torch.Tensor, mode: str, z0: float, z1: float, tau0: float | None) -> torch.Tensor:
    z = z.double()
    if mode == "G1":
        return torch.clamp((z - z0) / (z1 - z0), 0.0, 1.0)
    if mode == "G0":
        return (z > tau0).double()          # dấu bằng KHÔNG kích hoạt
    if mode == DISABLED:
        return torch.zeros_like(z)
    raise ValueError(f"gate mode không hợp lệ: {mode!r}")


# ----------------------------------------------------------------------------- hồ sơ (SPEC §8.1, §8.3, §8.6)

@dataclass
class C2UProfile:
    """Tính một lần cho mỗi (unit, khái niệm). Trường theo GĐ3 Gói 3.4, thêm `tau0` (SPEC §8.6)."""
    g: torch.Tensor              # [d] hướng triệt tiêu, float64
    mu_t: torch.Tensor           # [d]
    mu_c: torch.Tensor           # [d]
    z0: float
    z1: float
    gate_mode: str               # "G1" | "G0" | "disabled" (| "max_of_concepts" cho Avg-Direction)
    A_prime: torch.Tensor        # [N+1, d] float64
    b_beta: torch.Tensor         # [N+1] float64
    residual_branch: str         # "residual" | "small" | "fail_closed"
    tau0: float | None = None

    @property
    def h(self) -> torch.Tensor:
        return self.A_prime.T @ self.b_beta          # h ≈ g khi beta = 1

    def z_fn(self, X: torch.Tensor) -> torch.Tensor:
        """z(x) = x·(normalize(mu_t) − normalize(mu_c)), float64."""
        return X.double() @ (_l2n(self.mu_t) - _l2n(self.mu_c))

    def gate_fn(self, X: torch.Tensor, override: tuple | None = None) -> torch.Tensor:
        """s(x) ∈ [0, 1] cho bất kỳ vector nào; `override = (mode, z0, z1, tau0)` cho GĐ5 (SPEC §8.2)."""
        mode, z0, z1, tau0 = override if override is not None else (self.gate_mode, self.z0, self.z1, self.tau0)
        if mode == MAX_OF_CONCEPTS:
            raise ValueError("Avg-Direction: cổng là max của các cổng khái niệm, dùng edit_avg_direction")
        if mode == DISABLED:
            return torch.zeros(X.shape[0], dtype=torch.float64)
        return gate_from_z(self.z_fn(X), mode, z0, z1, tau0)


def residual_atom(A64: torch.Tensor, g: torch.Tensor, c2u_cfg: dict) -> tuple[torch.Tensor, torch.Tensor, str]:
    """SPEC §8.3: a = lstsq(Aᵀ, g); nhánh phần dư / phần dư nhỏ / fail-closed. Trả (A', b_beta, nhánh)."""
    A64, g = A64.double(), g.double()
    N, d = A64.shape
    a = torch.from_numpy(np.linalg.lstsq(A64.T.numpy(), g.numpy(), rcond=None)[0])
    p = A64.T @ a
    e = g - p
    eps = float(c2u_cfg["degenerate_eps"])
    ne, npn = float(e.norm()), float(p.norm())
    if not (_finite(a) and math.isfinite(ne) and math.isfinite(npn)):
        branch = FAIL_CLOSED
    elif ne > float(c2u_cfg["residual_threshold"]):
        r, b, branch = e / ne, torch.cat([a, torch.tensor([float(c2u_cfg["beta"]) * ne], dtype=torch.float64)]), "residual"
    elif npn > eps:
        r, b, branch = p / npn, torch.cat([a, torch.zeros(1, dtype=torch.float64)]), "small"
    else:
        branch = FAIL_CLOSED
    if branch == FAIL_CLOSED:
        r, b = torch.zeros(d, dtype=torch.float64), torch.zeros(N + 1, dtype=torch.float64)
    return torch.vstack([A64, r[None]]), b, branch


def _disabled_profile(g, mu_t, mu_c, A64) -> C2UProfile:
    N, d = A64.shape
    return C2UProfile(g=g, mu_t=mu_t, mu_c=mu_c, z0=math.nan, z1=math.nan, gate_mode=DISABLED,
                      A_prime=torch.vstack([A64, torch.zeros(1, d, dtype=torch.float64)]),
                      b_beta=torch.zeros(N + 1, dtype=torch.float64), residual_branch=FAIL_CLOSED, tau0=None)


def build_profile(profile_embs: torch.Tensor, calib_doc_embs: torch.Tensor, gate_calib_embs: torch.Tensor,
                  A: torch.Tensor, c2u_cfg: dict) -> C2UProfile:
    """SPEC §8.1–§8.3. `gate_calib_embs`: calib_query_embs (gate_quantile_space = query) hoặc calib_doc_embs (doc)."""
    eps = float(c2u_cfg["degenerate_eps"])
    T, C, A64 = profile_embs.double(), calib_doc_embs.double(), A.double()
    mu_t, mu_c = T.mean(0), C.mean(0)
    d = mu_t.shape[0]
    diff = mu_t - mu_c
    if not _finite(diff) or float(diff.norm()) <= eps:
        return _disabled_profile(torch.zeros(d, dtype=torch.float64), mu_t, mu_c, A64)
    v = diff / diff.norm()
    m = (C ** 2).mean(0)
    Dc = c2u_cfg["D"]
    D = torch.clamp(float(Dc["a"]) * m + float(Dc["b"]) * m.mean() + float(Dc["c"]), min=float(Dc["floor"]))
    u = -v / D
    if not _finite(u) or float(u.norm()) <= eps:
        return _disabled_profile(torch.zeros(d, dtype=torch.float64), mu_t, mu_c, A64)
    g = u / u.norm()
    A_prime, b_beta, branch = residual_atom(A64, g, c2u_cfg)
    if branch == FAIL_CLOSED:
        return _disabled_profile(g, mu_t, mu_c, A64)
    z_cal = (gate_calib_embs.double() @ (_l2n(mu_t) - _l2n(mu_c))).numpy()
    mode, z0, z1, tau0 = fit_gate(z_cal, c2u_cfg["gate"])
    return C2UProfile(g=g, mu_t=mu_t, mu_c=mu_c, z0=z0, z1=z1, gate_mode=mode, A_prime=A_prime,
                      b_beta=b_beta, residual_branch=branch, tau0=tau0)


# ----------------------------------------------------------------------------- chỉnh sửa (SPEC §8.4, §8.5)

@dataclass
class C2UEditResult:
    """GĐ3 Gói 3.4."""
    q_edited: torch.Tensor       # [B, d] float32, đã chuẩn hóa L2 (dòng gate-off: bản sao nguyên bit)
    gate_s: torch.Tensor         # [B, K]
    gate_s_max: torch.Tensor     # [B]
    z_score: torch.Tensor        # [B, K]
    direction_g: torch.Tensor    # [K, d]
    mu_t: torch.Tensor           # [K, d]
    realized_angle: torch.Tensor  # [B] arccos(<q', q>)
    eta: torch.Tensor            # [B]
    branch: list[str]            # "gate_off" | "zero_delta" | "full_step" | "bisect"


def c_min(c2u_cfg: dict) -> float:
    """max(cos(float32(0.2)), 0.98) (SPEC §8.4)."""
    return max(math.cos(float(np.float32(c2u_cfg["angle_cap"]))), float(c2u_cfg["cos_floor"]))


def _k_coef(q64: torch.Tensor, h: torch.Tensor, theta_req: torch.Tensor, eps_plane: float) -> torch.Tensor:
    """k_q = sin θ / sin(φ − θ), θ = max(0, min(θ_req, φ − ε_plane)); θ = 0 hoặc mẫu ≤ 0 thì k = 0."""
    hn = h / h.norm()
    phi = torch.arccos(torch.clamp(q64 @ hn, -1.0, 1.0))
    theta = torch.clamp(torch.minimum(theta_req, phi - eps_plane), min=0.0)
    den = torch.sin(phi - theta)
    ok = (theta > 0) & (den > 0)
    return torch.where(ok, torch.sin(theta) / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))


def _trust_region(q64: torch.Tensor, delta: torch.Tensor, cmin: float, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    """η = 1 nếu f(1) ≥ c_min, không thì bisection trên [0, 1] giữ cận dưới khả thi. Trả (eta, cần_bisect)."""
    def f(eta: torch.Tensor) -> torch.Tensor:
        return (_l2n(q64 + eta[:, None] * delta) * q64).sum(1)

    one = torch.ones(q64.shape[0], dtype=torch.float64)
    full = f(one) >= cmin
    lo, hi = torch.zeros_like(one), one.clone()
    for _ in range(iters):
        mid = (lo + hi) / 2
        feas = f(mid) >= cmin
        lo = torch.where(feas, mid, lo)
        hi = torch.where(feas, hi, mid)
    return torch.where(full, one, lo), ~full


def edit_queries(Q32: torch.Tensor, profiles: list[C2UProfile], head: ACRHead, c2u_cfg: dict,
                 s: torch.Tensor | None = None) -> C2UEditResult:
    """K = 1: chỉnh sửa đơn khái niệm (SPEC §8.4). K > 1: C2U-Compose (SPEC §8.5).
    `s` [B, K]: cổng tính sẵn (Avg-Direction và test biên); mặc định tính bằng `gate_fn` của từng hồ sơ."""
    Q32 = Q32.detach().cpu().float().contiguous()
    B, K = Q32.shape[0], len(profiles)
    q64 = Q32.double()
    z = torch.stack([p.z_fn(Q32) for p in profiles], 1)
    s = torch.stack([p.gate_fn(Q32) for p in profiles], 1) if s is None else s.double().reshape(B, K)
    s_max = s.max(1).values
    scale = float(c2u_cfg["theta_scale"])
    if K == 1:
        t = scale * s
    else:                                    # ngân sách chung B_q = min(0.3·max s, 0.2)
        t = scale * s
        budget = torch.clamp(scale * s_max, max=float(c2u_cfg["angle_cap"]))
        tot = t.sum(1)
        t = t * torch.where(tot > budget, budget / torch.where(tot > 0, tot, torch.ones_like(tot)),
                            torch.ones_like(tot))[:, None]
    w0e = torch.cat([head.weights(Q32), torch.zeros(B, 1)], 1)            # FP32
    delta = torch.zeros_like(q64)
    for c, p in enumerate(profiles):
        if p.residual_branch == FAIL_CLOSED:
            continue
        k = _k_coef(q64, p.h, t[:, c], float(c2u_cfg["eps_plane"]))
        w1 = (w0e.double() + k[:, None] * p.b_beta[None]).float()          # w'_q ép FP32
        delta = delta + (w1 - w0e).double() @ p.A_prime                     # phép trừ ở FP32
    on = s_max > 0
    moved = on & (delta.abs().sum(1) > 0)
    eta, bis = _trust_region(q64, delta, c_min(c2u_cfg), int(c2u_cfg["bisection_iters"]))
    eta = torch.where(moved, eta, torch.zeros_like(eta))
    out = Q32.clone()                                                        # gate-off: bản sao nguyên bit
    new = _l2n(q64 + eta[:, None] * delta).float()
    out[moved] = new[moved]
    cosang = (_l2n(out.double()) * _l2n(q64)).sum(1)
    angle = torch.where(moved, torch.arccos(torch.clamp(cosang, -1.0, 1.0)), torch.zeros_like(cosang))
    branch = ["gate_off" if not on[i] else "zero_delta" if not moved[i] else "bisect" if bis[i] else "full_step"
              for i in range(B)]
    return C2UEditResult(q_edited=out, gate_s=s, gate_s_max=s_max, z_score=z,
                         direction_g=torch.stack([p.g for p in profiles]), mu_t=torch.stack([p.mu_t for p in profiles]),
                         realized_angle=angle, eta=eta, branch=branch)


def avg_direction_profile(profiles: list[C2UProfile], A: torch.Tensor, c2u_cfg: dict) -> C2UProfile:
    """Avg-Direction (SPEC §8.5): ḡ = l2n(Σ_c g_c), dựng A', b cho ḡ theo §8.3. Cổng = max_c s_c (gọi edit_avg_direction)."""
    A64 = A.double()
    live = [p for p in profiles if p.residual_branch != FAIL_CLOSED]
    mu_t = torch.stack([p.mu_t for p in profiles]).mean(0)
    mu_c = torch.stack([p.mu_c for p in profiles]).mean(0)
    if not live:
        return _disabled_profile(torch.zeros(A64.shape[1], dtype=torch.float64), mu_t, mu_c, A64)
    gsum = torch.stack([p.g for p in live]).sum(0)
    if not _finite(gsum) or float(gsum.norm()) <= float(c2u_cfg["degenerate_eps"]):
        return _disabled_profile(torch.zeros(A64.shape[1], dtype=torch.float64), mu_t, mu_c, A64)
    gbar = gsum / gsum.norm()
    A_prime, b_beta, branch = residual_atom(A64, gbar, c2u_cfg)
    if branch == FAIL_CLOSED:
        return _disabled_profile(gbar, mu_t, mu_c, A64)
    return C2UProfile(g=gbar, mu_t=mu_t, mu_c=mu_c, z0=math.nan, z1=math.nan, gate_mode=MAX_OF_CONCEPTS,
                      A_prime=A_prime, b_beta=b_beta, residual_branch=branch, tau0=None)


def edit_avg_direction(Q32: torch.Tensor, profiles: list[C2UProfile], head: ACRHead, c2u_cfg: dict) -> C2UEditResult:
    """Avg-Direction: lái theo ḡ với một cổng s = max_c s_c. Kết quả ghi cổng và z của từng khái niệm."""
    Q32 = Q32.detach().cpu().float().contiguous()
    s = torch.stack([p.gate_fn(Q32) for p in profiles], 1)
    z = torch.stack([p.z_fn(Q32) for p in profiles], 1)
    avg = avg_direction_profile(profiles, head.A, c2u_cfg)
    res = edit_queries(Q32, [avg], head, c2u_cfg, s=s.max(1).values[:, None])
    res.gate_s, res.z_score = s, z
    res.direction_g = torch.stack([p.g for p in profiles])
    res.mu_t = torch.stack([p.mu_t for p in profiles])
    return res


# ----------------------------------------------------------------------------- dựng hồ sơ cho một unit

def unit_concept_profiles(cache: dict[str, Any], head: ACRHead, c2u_cfg: dict, gate_space: str,
                          concepts: list[str] | None = None) -> list[C2UProfile]:
    """Hồ sơ của một unit từ `cache_embeddings/<unit_id>.pt` (SPEC §6.2).
    Đơn khái niệm: `concepts=None`, profile = 20 tài liệu target. K=4: một hồ sơ cho mỗi khái niệm theo thứ tự
    config (`configs/arxiv_keywords.yaml` → multi_concept), chọn tài liệu profile theo `profile_label`."""
    if gate_space not in ("query", "doc"):
        raise ValueError(f"gate_quantile_space phải là 'query' hoặc 'doc', không phải {gate_space!r}")
    gate_calib = cache["calib_query_embs"] if gate_space == "query" else cache["calib_doc_embs"]
    P = cache["profile_embs"]
    if concepts is None:
        groups = [P]
    else:
        labels = list(cache["profile_label"])
        groups = []
        for c in concepts:
            idx = [i for i, lab in enumerate(labels) if lab == c]
            if not idx:
                raise ValueError(f"Không có tài liệu profile nào cho khái niệm {c!r}")
            groups.append(P[idx])
    return [build_profile(G, cache["calib_doc_embs"], gate_calib, head.A, c2u_cfg) for G in groups]
