"""Dữ liệu bộ ba (q, d⁺, d⁻) cho ACR (GĐ2 Gói 2.1; SPEC §2.4, §7.4).

Chỉ đọc `train_acr.jsonl` của split và embedding đã cache (`train_q_embs`, `train_d_embs`);
không bao giờ đọc `index_corpus` hay các tập đánh giá.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.split_units import compute_sha256, compute_text_hash


# SPEC §2.4 [ĐX-02]
def derive_seed(*parts) -> int:
    """Seed 32 bit từ tên bước: sha256("p1|p2|...")[:8]. Không dùng hash() của Python (đổi theo tiến trình)."""
    s = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


def np_rng(*parts) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(derive_seed(*parts)))


def torch_gen(*parts) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(derive_seed(*parts))


def parse_split_name(split: str) -> tuple[str, int]:
    """`arxiv_multi_seed2` → ("arxiv_multi", 2)."""
    dataset, sep, k = split.rpartition("_seed")
    if not sep or not dataset or not k.isdigit():
        raise ValueError(f"Tên split không đúng dạng <dataset>_seed<k>: {split!r}")
    return dataset, int(k)


@dataclass
class UnitData:
    """Embedding và hash văn bản tài liệu của `train_acr`, đúng thứ tự dòng trong file."""
    q: torch.Tensor            # [n, d] float32, truy vấn (mode query)
    d: torch.Tensor            # [n, d] float32, tài liệu d⁺ ghép cặp (mode doc)
    doc_hash: list[str]        # compute_text_hash(document) từng dòng (ĐX-11)
    row_ids: list[str]
    train_acr_sha256: str
    cache_sha256: str


# SPEC §6.2, §7.4
def load_unit_data(split_dir: Path, cache_path: Path) -> UnitData:
    rows_path = split_dir / "train_acr.jsonl"
    with open(rows_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    q, d = cache["train_q_embs"], cache["train_d_embs"]
    row_ids = [str(r["row_id"]) for r in rows]
    # Embedding phải khớp đúng từng dòng của train_acr.jsonl đang gắn (cùng bộ split với NB03).
    if list(cache["train_row_ids"]) != row_ids:
        raise ValueError(f"{cache_path.name}: train_row_ids không khớp {rows_path} (khác bộ split?)")
    if q.shape != d.shape or q.shape[0] != len(rows) or q.dtype != torch.float32 or d.dtype != torch.float32:
        raise ValueError(f"{cache_path.name}: shape/dtype embedding train không hợp lệ: {tuple(q.shape)}, {tuple(d.shape)}")
    if not (torch.isfinite(q).all() and torch.isfinite(d).all()):
        raise ValueError(f"{cache_path.name}: embedding train có NaN/Inf")
    return UnitData(
        q=q.contiguous(), d=d.contiguous(),
        doc_hash=[compute_text_hash(str(r["document"])) for r in rows],
        row_ids=row_ids,
        train_acr_sha256=compute_sha256(rows_path),
        cache_sha256=compute_sha256(cache_path),
    )


# SPEC §7.4 [PLAN] 90/10, seed [ĐX-08]
def split_train_val(n: int, val_fraction: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Chia theo dòng (quyết định 08/12/2026, kể cả MNLI). Trả về chỉ số train, val (đã sắp tăng dần)."""
    n_val = int(round(val_fraction * n))
    if not 0 < n_val < n:
        raise ValueError(f"Không chia được {n} dòng với val_fraction={val_fraction}")
    perm = rng.permutation(n)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


# SPEC §7.4 [PLAN] + [ĐX-11]
def sample_negatives(part: np.ndarray, doc_hash: list[str], rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Với mỗi dòng i của `part`, bốc d⁻ = một dòng khác **trong cùng phần** (train hoặc val).

    d⁻ phải có văn bản tài liệu khác d⁺ (so `compute_text_hash`); trùng thì bốc lại. Áp cho cả 4 bộ
    (quyết định 08/12/2026: bộ không có văn bản trùng thì kết quả như không kiểm).
    Thứ tự gọi rng cố định: duyệt `part` theo thứ tự, mỗi lần bốc là một `rng.integers(0, m - 1)`.
    Trả về (chỉ số d⁻ theo chỉ số dòng gốc, số lần phải bốc lại).
    """
    m = len(part)
    hashes = [doc_hash[int(j)] for j in part]
    if len(set(hashes)) < 2:
        raise ValueError("Mọi tài liệu trong phần này trùng văn bản; không bốc được d⁻")
    neg = np.empty(m, dtype=np.int64)
    redraws = 0
    for pos in range(m):
        while True:
            r = int(rng.integers(0, m - 1))
            j = r if r < pos else r + 1          # loại chính dòng đó
            if hashes[j] != hashes[pos]:
                break
            redraws += 1
        neg[pos] = part[j]
    return neg, redraws
