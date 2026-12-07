"""Mô hình ACR: từ điển atom A và head song tuyến W (GĐ2 Gói 2.2; SPEC §7.1–§7.3)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# SPEC §7.1
def atom_count(acr_cfg: dict, dataset: str, encoder: str) -> int:
    n_cfg = acr_cfg["N"]
    if dataset in n_cfg and dataset != "default":
        return int(n_cfg[dataset])
    return int(n_cfg["default"][encoder])


# SPEC §7.2
class ACR(nn.Module):
    def __init__(self, n_atoms: int, dim: int, gen: torch.Generator, tau: float, norm_eps: float):
        super().__init__()
        # A_raw ~ N(0, 1), W = I [PLAN]; float32
        self.A_raw = nn.Parameter(torch.randn(n_atoms, dim, generator=gen, dtype=torch.float32))
        self.W = nn.Parameter(torch.eye(dim, dtype=torch.float32))
        self.tau = float(tau)
        self.norm_eps = float(norm_eps)

    def atoms(self) -> torch.Tensor:
        return F.normalize(self.A_raw, dim=1)

    def forward(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        A = self.atoms()
        Wt = torch.softmax(((X @ self.W) @ A.T) / self.tau, dim=1)
        R = Wt @ A
        Z = R / (R.norm(dim=1, keepdim=True) + self.norm_eps)
        return Z, Wt


# SPEC §7.3
def loss_terms(model: ACR, q: torch.Tensor, p: torch.Tensor, n: torch.Tensor, acr_cfg: dict) -> dict[str, torch.Tensor]:
    """Loss **từng dòng** (chưa lấy trung bình) và hai chỉ số báo cáo (Gói 3 tiêu chí nghiệm thu)."""
    log_eps = float(acr_cfg["log_eps"])
    Zq, Wq = model(q)
    Zp, Wp = model(p)
    Zn, Wn = model(n)
    cos = lambda a, b: F.cosine_similarity(a, b, dim=1)  # noqa: E731
    cqp, cqn = cos(Zq, Zp), cos(Zq, Zn)
    tri = F.relu(float(acr_cfg["margin"]) - cqp + cqn)
    cos_align = [cos(Zq, q), cos(Zp, p), cos(Zn, n)]
    align = sum(1 - c for c in cos_align)
    ent = sum(-(Wx * torch.log(Wx + log_eps)).sum(1) for Wx in (Wq, Wp, Wn))
    total = tri + float(acr_cfg["lambda_align"]) * align + float(acr_cfg["lambda_ent"]) * ent
    return {
        "total": total, "tri": tri, "align": align, "ent": ent,
        "cos_align": sum(cos_align) / 3,                 # trung bình cos(z_x, ē_x) trên q, d⁺, d⁻
        "triplet_acc": (cqp > cqn).to(torch.float32),    # tỷ lệ cos(z_q, z_d⁺) > cos(z_q, z_d⁻)
    }
