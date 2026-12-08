"""Mã hóa văn bản đóng băng cho 60 unit và nhóm transforms/ext (SPEC §6, §18.4)."""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F
import yaml

# SPEC §6.2: thứ tự ánh xạ nhóm → file nguồn (không đọc index_queries.jsonl)
GROUP_FILES: dict[str, str] = {
    "train": "train_acr.jsonl",
    "profile": "target_profile.jsonl",
    "calib": "calibration_control.jsonl",
    "calib_labeled": "calibration_labeled.jsonl",
    "index": "index_corpus.jsonl",
    "val": "val_queries.jsonl",
    "confirm": "confirm_queries.jsonl",
    "test": "test_queries.jsonl",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML không hợp lệ: {path}")
    return data


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    """Ghi nguyên tử file .pt qua file tạm rồi os.replace (SPEC §18.4)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _resolve_splits(split_args: list[str], splits_dir: Path, base_cfg: dict[str, Any]) -> list[str]:
    available = sorted(p.name for p in splits_dir.iterdir() if p.is_dir())
    if split_args == ["all"]:
        return available
    if split_args == ["single"]:
        multi_prefix = f"{base_cfg['dataset_multi']}_"
        return [s for s in available if not s.startswith(multi_prefix)]
    missing = [s for s in split_args if not (splits_dir / s).is_dir()]
    if missing:
        raise FileNotFoundError(f"Không tìm thấy thư mục split trong {splits_dir}: {missing}")
    return list(split_args)


def _parse_shard(shard_str: str | None) -> tuple[int, int]:
    if not shard_str:
        return 0, 1
    parts = shard_str.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard phải có dạng i/n, nhận {shard_str!r}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"--shard không hợp lệ: {shard_str!r}")
    return idx, total


# SPEC §6.1
def load_encoder(enc_cfg: dict[str, Any], revision: str | None, device: str) -> Any:
    """Nạp SentenceTransformer ở chế độ eval, float32, đúng max_seq_length và padding_side."""
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel

    dtype_key = "dtype" if "dtype" in inspect.signature(AutoModel.from_pretrained).parameters else "torch_dtype"
    hf_id = str(enc_cfg["hf_id"])
    model = SentenceTransformer(
        hf_id,
        revision=revision,
        device=device,
        model_kwargs={dtype_key: torch.float32},
    )
    model.eval()
    model.max_seq_length = int(enc_cfg["max_seq_length"])
    if enc_cfg.get("padding_side"):
        model.tokenizer.padding_side = str(enc_cfg["padding_side"])
    return model


# SPEC §6.1
def encode_texts(
    model: Any,
    texts: list[str],
    enc_cfg: dict[str, Any],
    mode: str,
    batch_size: int,
) -> torch.Tensor:
    """Mã hóa danh sách văn bản ở mode 'query' hoặc 'doc', chuẩn hóa L2, float32 trên CPU."""
    if mode not in ("query", "doc"):
        raise ValueError(f"mode không hợp lệ: {mode!r}")
    expected_dim = int(enc_cfg["dim"])
    if not texts:
        return torch.empty((0, expected_dim), dtype=torch.float32)

    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "convert_to_tensor": True,
        "normalize_embeddings": False,
        "show_progress_bar": False,
    }
    if mode == "query":
        if enc_cfg.get("query_prompt_name"):
            kwargs["prompt_name"] = str(enc_cfg["query_prompt_name"])
        elif enc_cfg.get("query_prompt"):
            kwargs["prompt"] = str(enc_cfg["query_prompt"])
    else:
        if enc_cfg.get("doc_prompt"):
            kwargs["prompt"] = str(enc_cfg["doc_prompt"])

    with torch.no_grad():
        raw = model.encode(texts, **kwargs)
    if not isinstance(raw, torch.Tensor):
        raw = torch.as_tensor(raw)
    embs = F.normalize(raw.to(dtype=torch.float32), p=2, dim=-1).cpu().contiguous()

    if embs.shape != (len(texts), expected_dim):
        raise AssertionError(f"Shape {tuple(embs.shape)} != {(len(texts), expected_dim)}")
    if not torch.isfinite(embs).all():
        raise AssertionError("Phát hiện NaN hoặc Inf trong embedding.")
    max_norm_err = float((embs.norm(p=2, dim=-1) - 1.0).abs().max().item()) if len(texts) else 0.0
    if max_norm_err >= 1e-5:
        raise AssertionError(f"Sai số chuẩn L2 = {max_norm_err} >= 1e-5")
    return embs


# SPEC §6.2
def encode_base_unit(
    split_dir: Path,
    model: Any,
    enc_cfg: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    """Mã hóa đầy đủ 8 nhóm của một split cho cache_embeddings/<unit_id>.pt."""
    payload: dict[str, Any] = {}
    groups_rows = {g: _read_jsonl(split_dir / fname) for g, fname in GROUP_FILES.items()}

    for g, rows in groups_rows.items():
        payload[f"{g}_row_ids"] = [str(r["row_id"]) for r in rows]
        payload[f"{g}_is_target"] = torch.tensor([int(r["is_target"]) for r in rows], dtype=torch.int64)
        payload[f"{g}_label"] = [str(r["label"]) for r in rows]
        payload[f"{g}_control_label"] = [str(r["control_label"]) for r in rows]

    payload["train_q_embs"] = encode_texts(model, [r["query"] for r in groups_rows["train"]], enc_cfg, "query", batch_size)
    payload["train_d_embs"] = encode_texts(model, [r["document"] for r in groups_rows["train"]], enc_cfg, "doc", batch_size)
    payload["profile_embs"] = encode_texts(model, [r["document"] for r in groups_rows["profile"]], enc_cfg, "doc", batch_size)
    payload["calib_doc_embs"] = encode_texts(model, [r["document"] for r in groups_rows["calib"]], enc_cfg, "doc", batch_size)
    payload["calib_query_embs"] = encode_texts(model, [r["query"] for r in groups_rows["calib"]], enc_cfg, "query", batch_size)
    # ĐX-07: calib_labeled_embs (query) + calib_labeled_doc_embs (doc)
    payload["calib_labeled_embs"] = encode_texts(
        model, [r["query"] for r in groups_rows["calib_labeled"]], enc_cfg, "query", batch_size
    )
    payload["calib_labeled_doc_embs"] = encode_texts(
        model, [r["document"] for r in groups_rows["calib_labeled"]], enc_cfg, "doc", batch_size
    )
    payload["index_embs"] = encode_texts(model, [r["document"] for r in groups_rows["index"]], enc_cfg, "doc", batch_size)
    payload["val_q_embs"] = encode_texts(model, [r["query"] for r in groups_rows["val"]], enc_cfg, "query", batch_size)
    payload["confirm_q_embs"] = encode_texts(model, [r["query"] for r in groups_rows["confirm"]], enc_cfg, "query", batch_size)
    payload["test_q_embs"] = encode_texts(model, [r["query"] for r in groups_rows["test"]], enc_cfg, "query", batch_size)
    return payload


# SPEC §6.3, §9.5
def encode_transforms_unit(
    split_dir: Path,
    model: Any,
    enc_cfg: dict[str, Any],
    transforms_cfg: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    """Mã hóa truy vấn biến đổi (Injection / Zou-noise) cho val/confirm/test."""
    inj_suffix = str(transforms_cfg["injection_suffix"])
    zou_suffix = str(transforms_cfg["zou_suffix"])
    payload: dict[str, Any] = {}
    for stage, fname in (("val", "val_queries.jsonl"), ("confirm", "confirm_queries.jsonl"), ("test", "test_queries.jsonl")):
        rows = _read_jsonl(split_dir / fname)
        payload[f"{stage}_row_ids"] = [str(r["row_id"]) for r in rows]
        for tname, suffix in (("injection", inj_suffix), ("zou", zou_suffix)):
            texts = [f"{r['query']}{suffix}" for r in rows]
            payload[f"{stage}_{tname}_q_embs"] = encode_texts(model, texts, enc_cfg, "query", batch_size)
    return payload


# SPEC §6.3
def encode_ext_unit(
    split_name: str,
    model: Any,
    enc_cfg: dict[str, Any],
    batch_size: int,
    kg_dir: Path,
    e2e_dir: Path,
) -> dict[str, Any]:
    """Mã hóa thực thể đồ thị (mode tài liệu), câu hỏi 2-hop và e2e_queries (mode truy vấn)."""
    payload: dict[str, Any] = {}

    ent_path = kg_dir / split_name / "entities.jsonl"
    if not ent_path.exists():
        raise FileNotFoundError(f"Thiếu file thực thể cho --groups ext: {ent_path}")
    entities = _read_jsonl(ent_path)
    payload["entities_row_ids"] = [str(r.get("entity_id", r.get("name", i))) for i, r in enumerate(entities)]
    payload["entities_embs"] = encode_texts(
        model, [str(r["name"]) for r in entities], enc_cfg, "doc", batch_size
    )

    for grp_key, path in (
        ("twohop_target", kg_dir / split_name / "twohop_target.jsonl"),
        ("twohop_control", kg_dir / split_name / "twohop_control.jsonl"),
        ("e2e", e2e_dir / split_name / "e2e_queries.jsonl"),
    ):
        if path.exists():
            rows = _read_jsonl(path)
            payload[f"{grp_key}_row_ids"] = [str(r["row_id"]) for r in rows]
            payload[f"{grp_key}_embs"] = encode_texts(
                model, [str(r["query"]) for r in rows], enc_cfg, "query", batch_size
            )
    return payload


def run_encode(
    split_args: list[str],
    encoder_names: list[str],
    groups: str | None = None,
    shard: str | None = None,
    configs_dir: Path = Path("configs"),
    splits_dir: Path = Path("processed_splits"),
    kg_dir: Path = Path("kg"),
    e2e_dir: Path = Path("e2e_data"),
) -> list[Path]:
    """Điều phối mã hóa các unit theo shard, bỏ qua file đã tồn tại (SPEC §6, §18.4)."""
    base_cfg = _load_yaml(configs_dir / "base.yaml")
    enc_all_cfg = _load_yaml(configs_dir / "encoders.yaml")
    pinned = json.loads((configs_dir / "models_pinned.json").read_text(encoding="utf-8"))
    batch_size = int(base_cfg["encode"]["batch_size"])

    transforms_cfg = _load_yaml(configs_dir / "transforms.yaml") if groups == "transforms" else None

    if groups is None:
        out_dir = Path("cache_embeddings")
    elif groups == "transforms":
        out_dir = Path("cache_embeddings_transforms")
    elif groups == "ext":
        out_dir = Path("cache_embeddings_ext")
    else:
        raise ValueError(f"--groups không hợp lệ: {groups!r}")
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = _resolve_splits(split_args, splits_dir, base_cfg)
    shard_idx, shard_total = _parse_shard(shard)

    # Thứ tự cố định rồi chia shard j % n (SPEC §18.4). Xếp theo (encoder, split), không theo unit_id:
    # theo unit_id thì 4 encoder của mỗi split xen kẽ đều đặn, shard 0 luôn nhận bge+minilm, shard 1 nhận
    # e5+qwen3 (nặng nhất) → một GPU ngồi không. Theo encoder trước thì mỗi shard nhận ~nửa unit của từng encoder.
    all_units = sorted(
        ((f"{sp}_{enc}", sp, enc) for sp in splits for enc in encoder_names),
        key=lambda x: (x[2], x[1]),
    )
    shard_units = [u for j, u in enumerate(all_units) if j % shard_total == shard_idx]
    pending = [(uid, sp, enc) for uid, sp, enc in shard_units if not (out_dir / f"{uid}.pt").exists()]

    print(
        f"[encode_cache] groups={groups or 'base'} shard={shard_idx}/{shard_total} "
        f"tổng={len(shard_units)}, cần làm={len(pending)}, bỏ qua={len(shard_units) - len(pending)}"
    )
    if not pending:
        return []

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    written: list[Path] = []

    # Gom theo encoder để chỉ nạp mỗi mô hình 1 lần trên mỗi shard
    by_encoder: dict[str, list[tuple[str, str]]] = {}
    for uid, sp, enc in pending:
        by_encoder.setdefault(enc, []).append((uid, sp))

    for enc in encoder_names:
        items = by_encoder.get(enc)
        if not items:
            continue
        enc_cfg = enc_all_cfg[enc]
        hf_id = str(enc_cfg["hf_id"])
        if hf_id not in pinned:
            raise KeyError(f"Thiếu revision cho {hf_id!r} trong {configs_dir / 'models_pinned.json'}")
        rev = str(pinned[hf_id])

        print(f"[encode_cache] Nạp encoder {enc} ({hf_id} @ {rev[:10]}) trên {device} cho {len(items)} unit...")
        model = load_encoder(enc_cfg, rev, device)
        try:
            for uid, sp in items:
                out_path = out_dir / f"{uid}.pt"
                if groups is None:
                    payload = encode_base_unit(splits_dir / sp, model, enc_cfg, batch_size)
                elif groups == "transforms":
                    assert transforms_cfg is not None
                    payload = encode_transforms_unit(splits_dir / sp, model, enc_cfg, transforms_cfg, batch_size)
                else:
                    payload = encode_ext_unit(sp, model, enc_cfg, batch_size, kg_dir, e2e_dir)
                _atomic_torch_save(out_path, payload)
                written.append(out_path)
                print(f"[encode_cache] Đã ghi {out_path}")
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mã hóa đóng băng (SPEC §6, §18.4).")
    p.add_argument("--splits", nargs="+", required=True, help="all | single | danh sách tên split.")
    p.add_argument("--encoders", nargs="+", choices=["minilm", "bge", "e5", "qwen3"], required=True)
    p.add_argument("--groups", choices=["transforms", "ext"], default=None)
    p.add_argument("--shard", default=None, help="Shard dạng i/n (vd 0/2).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_encode(
        split_args=args.splits,
        encoder_names=args.encoders,
        groups=args.groups,
        shard=args.shard,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
