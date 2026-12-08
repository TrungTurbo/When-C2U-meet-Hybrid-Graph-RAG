"""Truy xuất dense: điểm float64 trên CPU và xếp hạng phá hòa ổn định (SPEC §2.1 ĐX-03, §2.5 ĐX-04).

GĐ3 dùng cho bảng Raw so với C2U ở kiểm thử khô; GĐ4–GĐ5 dùng lại.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch


# SPEC §2.1 [ĐX-03]
def dense_scores(Q: torch.Tensor, D: torch.Tensor) -> np.ndarray:
    """Điểm [B, n] = q·d tính float64 trên CPU, để hai máy cho cùng thứ hạng."""
    return (Q.detach().cpu().double() @ D.detach().cpu().double().T).numpy()


# SPEC §2.5 [ĐX-04]
def tie_keys(row_ids: list[str]) -> np.ndarray:
    return np.array([int(hashlib.sha256(r.encode("utf-8")).hexdigest()[:16], 16) for r in row_ids], dtype=np.uint64)


def stable_rank(scores: np.ndarray, tie: np.ndarray) -> np.ndarray:
    """Chỉ số tài liệu theo điểm giảm dần; bằng điểm thì `sha256(row_id)` tăng dần. `scores` 1D hoặc [B, n]."""
    s = np.asarray(scores, dtype=np.float64)
    return np.lexsort((np.broadcast_to(tie, s.shape), -s), axis=-1)


def topk(scores: np.ndarray, tie: np.ndarray, k: int) -> np.ndarray:
    return stable_rank(scores, tie)[..., :k]
