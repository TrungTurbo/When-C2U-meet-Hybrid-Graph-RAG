"""Kiểm thử toàn vẹn dữ liệu & Sanity Raw retrieval cuối NB03 (SPEC §15.1, Plan GĐ1 Gói 1.4)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from src import split_units as su

SPLITS_DIR = Path("processed_splits")
MANIFESTS_DIR = Path("manifests")
CACHE_DIR = Path("cache_embeddings")
CONFIGS_DIR = Path("configs")

EMB_KEYS_AND_MODES: tuple[tuple[str, str], ...] = (
    ("train_q_embs", "train"),
    ("train_d_embs", "train"),
    ("profile_embs", "profile"),
    ("calib_doc_embs", "calib"),
    ("calib_query_embs", "calib"),
    ("calib_labeled_embs", "calib_labeled"),
    ("calib_labeled_doc_embs", "calib_labeled"),
    ("index_embs", "index"),
    ("val_q_embs", "val"),
    ("confirm_q_embs", "confirm"),
    ("test_q_embs", "test"),
)

META_GROUPS: tuple[str, ...] = (
    "train",
    "profile",
    "calib",
    "calib_labeled",
    "index",
    "val",
    "confirm",
    "test",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _require_data_dirs() -> None:
    if not SPLITS_DIR.is_dir() or not CACHE_DIR.is_dir():
        pytest.skip("Chưa có processed_splits/ hoặc cache_embeddings/ (chạy trong NB03).")


def check_splits_integrity(
    splits_dir: Path = SPLITS_DIR,
    manifests_dir: Path = MANIFESTS_DIR,
    configs_dir: Path = CONFIGS_DIR,
) -> list[str]:
    """Kiểm tra rời rạc §5.5 cho toàn bộ 15 thư mục split."""
    base_cfg = _load_yaml(configs_dir / "base.yaml")
    arxiv_cfg = _load_yaml(configs_dir / "arxiv_keywords.yaml")
    concept_names = [str(c["name"]) for c in arxiv_cfg["multi_concept"]["concepts"]]
    datasets = [*base_cfg["datasets_single"], base_cfg["dataset_multi"]]
    want = sorted(f"{d}_seed{k}" for d in datasets for k in range(1, len(base_cfg["seeds_split"]) + 1))

    got = sorted(p.name for p in splits_dir.iterdir() if p.is_dir())
    assert got == want, f"Danh sách thư mục split không khớp: {got} != {want}"

    for split_name in want:
        sdir = splits_dir / split_name
        split_data = {fname: _read_jsonl(sdir / fname) for fname in su.FILE_SCHEMAS}
        is_multi = split_name.startswith(f"{base_cfg['dataset_multi']}_")
        su.verify_split_disjointness(
            split_name,
            split_data,
            is_multi=is_multi,
            concept_names=concept_names if is_multi else None,
        )
        assert (manifests_dir / f"{split_name}.json").is_file(), f"Thiếu manifest cho {split_name}"
    return want


def _compute_raw_val_metrics(payload: dict[str, Any], k_hit: int = 5) -> tuple[float, float, bool]:
    """Tính Raw target Hit@5 và Raw own-label Hit@5 trên val (SPEC §2.1, §2.5, §9.1)."""
    q = payload["val_q_embs"].to(torch.float64).numpy()
    d = payload["index_embs"].to(torch.float64).numpy()
    scores = q @ d.T

    idx_ids = payload["index_row_ids"]
    tie = np.array([int(hashlib.sha256(str(r).encode("utf-8")).hexdigest()[:16], 16) for r in idx_ids], dtype=np.uint64)

    idx_is_target = payload["index_is_target"].numpy()
    idx_clab = payload["index_control_label"]
    val_is_target = payload["val_is_target"].numpy()
    val_clab = payload["val_control_label"]

    tgt_hits: list[int] = []
    own_hits: list[int] = []
    for i in range(len(q)):
        order = np.lexsort((tie, -scores[i]))[:k_hit]
        if int(val_is_target[i]) == 1:
            tgt_hits.append(int(any(int(idx_is_target[j]) == 1 for j in order)))
        else:
            q_cl = val_clab[i]
            own_hits.append(int(any(idx_clab[j] == q_cl for j in order)))

    raw_tgt_h5 = float(np.mean(tgt_hits))
    raw_own_h5 = float(np.mean(own_hits))
    saturated = raw_own_h5 >= 0.99
    return raw_tgt_h5, raw_own_h5, saturated


def check_embeddings_and_sanity(
    splits_dir: Path = SPLITS_DIR,
    cache_dir: Path = CACHE_DIR,
    configs_dir: Path = CONFIGS_DIR,
) -> list[dict[str, Any]]:
    """Kiểm tra đủ 60 file .pt, chuẩn L2, NaN/Inf và in Raw H5 + cờ bão hòa."""
    base_cfg = _load_yaml(configs_dir / "base.yaml")
    enc_cfg = _load_yaml(configs_dir / "encoders.yaml")
    datasets = [*base_cfg["datasets_single"], base_cfg["dataset_multi"]]
    splits = sorted(f"{d}_seed{k}" for d in datasets for k in range(1, len(base_cfg["seeds_split"]) + 1))
    encoders = [str(e) for e in base_cfg["encoders"]]
    k_hit = int(base_cfg["retrieval"]["k_hit"])

    rows_report: list[dict[str, Any]] = []
    print("\n=== SANITY RAW RETRIEVAL (VAL) ===")
    print(f"{'unit_id':<30} {'max|norm-1|':>12} {'Raw_Tgt_H5':>11} {'Raw_Own_H5':>11} {'Sat(>=99%)':>10}")

    for sp in splits:
        expected_ids = {
            g: [r["row_id"] for r in _read_jsonl(splits_dir / sp / fname)]
            for g, fname in (
                ("train", "train_acr.jsonl"),
                ("profile", "target_profile.jsonl"),
                ("calib", "calibration_control.jsonl"),
                ("calib_labeled", "calibration_labeled.jsonl"),
                ("index", "index_corpus.jsonl"),
                ("val", "val_queries.jsonl"),
                ("confirm", "confirm_queries.jsonl"),
                ("test", "test_queries.jsonl"),
            )
        }
        for enc in encoders:
            unit_id = f"{sp}_{enc}"
            pt_path = cache_dir / f"{unit_id}.pt"
            assert pt_path.is_file(), f"Thiếu file embedding: {pt_path}"
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            exp_dim = int(enc_cfg[enc]["dim"])

            for g in META_GROUPS:
                for suffix in ("row_ids", "is_target", "label", "control_label"):
                    assert f"{g}_{suffix}" in payload, f"{unit_id}: thiếu khóa {g}_{suffix}"
                assert list(payload[f"{g}_row_ids"]) == expected_ids[g], f"{unit_id}: lệch {g}_row_ids"
                assert len(payload[f"{g}_is_target"]) == len(expected_ids[g])
                assert len(payload[f"{g}_label"]) == len(expected_ids[g])
                assert len(payload[f"{g}_control_label"]) == len(expected_ids[g])

            max_err = 0.0
            for emb_key, grp_key in EMB_KEYS_AND_MODES:
                assert emb_key in payload, f"{unit_id}: thiếu {emb_key}"
                t = payload[emb_key]
                assert isinstance(t, torch.Tensor), f"{unit_id}/{emb_key} không phải Tensor"
                assert t.dtype == torch.float32, f"{unit_id}/{emb_key}: dtype {t.dtype} != float32"
                assert t.shape == (len(expected_ids[grp_key]), exp_dim), (
                    f"{unit_id}/{emb_key}: shape {tuple(t.shape)} != {(len(expected_ids[grp_key]), exp_dim)}"
                )
                assert torch.isfinite(t).all(), f"{unit_id}/{emb_key}: chứa NaN hoặc Inf"
                err = float((t.norm(p=2, dim=-1) - 1.0).abs().max().item())
                assert err < 1e-5, f"{unit_id}/{emb_key}: |norm-1| = {err} >= 1e-5"
                max_err = max(max_err, err)

            raw_tgt_h5, raw_own_h5, sat = _compute_raw_val_metrics(payload, k_hit=k_hit)
            rows_report.append(
                {
                    "unit_id": unit_id,
                    "max_norm_err": max_err,
                    "raw_target_h5": raw_tgt_h5,
                    "raw_own_h5": raw_own_h5,
                    "saturated": sat,
                }
            )
            print(f"{unit_id:<30} {max_err:12.2e} {raw_tgt_h5:11.4f} {raw_own_h5:11.4f} {str(sat):>10}")

    assert len(rows_report) == len(splits) * len(encoders)
    return rows_report


def test_splits_disjointness_all():
    _require_data_dirs()
    splits = check_splits_integrity()
    assert len(splits) == 15


def test_embeddings_integrity_and_sanity():
    _require_data_dirs()
    report = check_embeddings_and_sanity()
    assert len(report) == 60
