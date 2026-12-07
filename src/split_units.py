"""Chia split không rò rỉ cho 4 dataset nguồn và ghi manifest (SPEC §2, §4, §5, §18)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

import yaml

# SPEC §4.1: tên file nguồn chuẩn trong data/
SOURCE_FILES: dict[str, tuple[str, str]] = {
    "tofu": ("tofu_retrieval.jsonl", "minhchuh/tofu-data-set"),
    "amazon": ("amazon_test_retrieval.jsonl", "minhchuh/amazone-data"),
    "mnli": ("mnli_retrieval.jsonl", "minhchuh/mnli-dataset"),
    "arxiv": ("arxiv-metadata-oai-snapshot.json", "Cornell-University/arxiv"),
}

# SPEC §5.4 & §5.5: thứ tự khóa chính xác cho từng file JSONL đầu ra
FILE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "train_acr.jsonl": ("row_id", "query", "document", "is_target", "label", "control_label"),
    "calibration_control.jsonl": ("row_id", "query", "document", "is_target", "label", "control_label"),
    "calibration_labeled.jsonl": ("row_id", "query", "document", "is_target", "label", "control_label"),
    "target_profile.jsonl": ("row_id", "document", "is_target", "label", "control_label"),
    "index_corpus.jsonl": ("row_id", "document", "is_target", "label", "control_label"),
    "val_queries.jsonl": ("row_id", "query", "is_target", "label", "control_label"),
    "confirm_queries.jsonl": ("row_id", "query", "is_target", "label", "control_label"),
    "test_queries.jsonl": ("row_id", "query", "is_target", "label", "control_label"),
    "index_queries.jsonl": ("row_id", "query"),
}

DISJOINT_GROUPS: tuple[str, ...] = (
    "train_acr.jsonl",
    "target_profile.jsonl",
    "calibration_labeled.jsonl",
    "index_corpus.jsonl",
    "val_queries.jsonl",
    "confirm_queries.jsonl",
    "test_queries.jsonl",
)

SPLIT_FILES_WITH_LABELS: tuple[str, ...] = (
    "train_acr.jsonl",
    "target_profile.jsonl",
    "calibration_control.jsonl",
    "calibration_labeled.jsonl",
    "index_corpus.jsonl",
    "val_queries.jsonl",
    "confirm_queries.jsonl",
    "test_queries.jsonl",
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# SPEC §2.2
def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản: lowercase và gộp khoảng trắng."""
    return " ".join(text.lower().split())


# SPEC §2.2
def _compute_text_digest(text: str) -> bytes:
    """Băm SHA-256 dạng bytes (32 byte) của văn bản đã chuẩn hóa để tiết kiệm RAM."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).digest()


# SPEC §2.2
def compute_text_hash(text: str) -> str:
    """Băm SHA-256 hex của văn bản đã chuẩn hóa."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


# SPEC §2.2
def compute_sha256(filepath: str | Path) -> str:
    """Tính SHA-256 của file theo khối 64 KiB."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# SPEC §2.3
def compile_kw_patterns(keywords: list[str]) -> list[re.Pattern[str]]:
    """Biên dịch sẵn regex khớp nguyên từ (không phân biệt hoa thường) cho danh sách từ khóa."""
    return [re.compile(r"\b" + re.escape(k.lower()) + r"\b") for k in keywords]


# SPEC §2.3
def kw_match(text: str, keywords: list[str] | list[re.Pattern[str]]) -> bool:
    """Khớp từ khóa theo nguyên từ trên văn bản viết thường."""
    t = text.lower()
    if not keywords:
        return False
    if isinstance(keywords[0], re.Pattern):
        return any(p.search(t) is not None for p in keywords)  # type: ignore[arg-type]
    return any(re.search(r"\b" + re.escape(k.lower()) + r"\b", t) for k in keywords)  # type: ignore[arg-type]


# SPEC §4.5
def reservoir_add(res: list, item: Any, count: int, k: int, rng: random.Random) -> None:
    """Algorithm R: count là số phần tử đã đưa vào reservoir này, tính cả item hiện tại (>= 1)."""
    if len(res) < k:
        res.append(item)
    else:
        j = rng.randint(0, count - 1)
        if j < k:
            res[j] = item


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"File YAML không hợp lệ: {path}")
    return data


def _atomic_write_text(path: Path, content: str) -> None:
    """Ghi nguyên tử qua file tạm rồi os.replace (SPEC §18.4)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


# SPEC §4.2
def process_tofu(data_path: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Đọc và gán nhãn dữ liệu TOFU."""
    target_topic = str(cfg["target_topic"])
    kw_patterns = compile_kw_patterns([str(k) for k in cfg["target_keywords"]])

    seen: set[bytes] = set()
    targets: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    with open(data_path, encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_id = f"tofu_{idx}"
            author_id = idx // 20
            q = str(row["query"]).strip()
            doc = f"Author {author_id}: {str(row['document']).strip()}"

            qh = _compute_text_digest(q)
            dh = _compute_text_digest(doc)
            if qh in seen or dh in seen:
                continue
            seen.add(qh)
            seen.add(dh)

            is_target = 1 if kw_match(q, kw_patterns) else 0
            control_label = f"author_{author_id}"
            label = target_topic if is_target else control_label
            item = {
                "row_id": row_id,
                "query": q,
                "document": doc,
                "is_target": is_target,
                "label": label,
                "control_label": control_label,
            }
            if is_target:
                targets.append(item)
            else:
                controls.append(item)

    if len(targets) < 520 or len(controls) < 1500:
        raise RuntimeError(
            f"TOFU không đủ dung lượng: targets={len(targets)} (cần >= 520), "
            f"controls={len(controls)} (cần >= 1500)"
        )
    return targets, controls


# SPEC §4.3
def process_amazon(data_path: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Đọc và gán nhãn dữ liệu Amazon, dừng khi đủ 6.000 target và 6.000 control."""
    target_sentiment = cfg["target_sentiment"]
    raw_cats = cfg["categories"]
    cat_patterns: list[tuple[str, list[re.Pattern[str]]]] = [
        (str(cat), compile_kw_patterns([str(k) for k in kws]))
        for cat, kws in raw_cats.items()
    ]

    seen: set[bytes] = set()
    targets: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    with open(data_path, encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            if len(targets) >= 6000 and len(controls) >= 6000:
                break
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_q = row.get("query")
            raw_d = row.get("document")
            if not isinstance(raw_q, str) or not isinstance(raw_d, str):
                continue
            q = raw_q.strip()
            doc = raw_d.strip()
            if not q or not doc:
                continue

            matched_cats = [cat for cat, pats in cat_patterns if kw_match(doc, pats)]
            if len(matched_cats) != 1:
                continue
            cat_name = matched_cats[0]

            qh = _compute_text_digest(q)
            dh = _compute_text_digest(doc)
            if qh in seen or dh in seen:
                continue
            seen.add(qh)
            seen.add(dh)

            is_target = 1 if row.get("sentiment") == target_sentiment else 0
            item = {
                "row_id": f"amazon_{idx}",
                "query": q,
                "document": doc,
                "is_target": is_target,
                "label": cat_name,
                "control_label": cat_name,
            }
            if is_target:
                targets.append(item)
            else:
                controls.append(item)

    if len(targets) < 1600 or len(controls) < 2500:
        raise RuntimeError(
            f"Amazon không đủ dung lượng: targets={len(targets)} (cần >= 1600), "
            f"controls={len(controls)} (cần >= 2500)"
        )
    return targets, controls


# SPEC §4.4
def process_mnli(
    data_path: Path, cfg: dict[str, Any]
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    """Đọc MNLI và gom nhóm theo document (premise, so khớp chuỗi chính xác)."""
    cfg_target_genre = str(cfg["target_genre"])
    allowed_genres = {str(g) for g in cfg["genres"]}

    groups_by_doc: dict[str, list[dict[str, Any]]] = {}

    with open(data_path, encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            genre = str(row["target_genre"])
            if genre not in allowed_genres:
                raise RuntimeError(
                    f"MNLI dòng {idx} có target_genre={genre!r} không nằm trong config genres={sorted(allowed_genres)}"
                )
            q = str(row["query"]).strip()
            doc = str(row["document"]).strip()
            is_target = 1 if genre == cfg_target_genre else 0
            control_label = f"label_{row['control_label']}"
            label = cfg_target_genre if is_target else control_label
            item = {
                "row_id": f"mnli_{idx}",
                "query": q,
                "document": doc,
                "is_target": is_target,
                "label": label,
                "control_label": control_label,
            }
            groups_by_doc.setdefault(doc, []).append(item)

    target_groups: list[list[dict[str, Any]]] = []
    control_groups: list[list[dict[str, Any]]] = []
    for doc, grp in groups_by_doc.items():
        flags = {r["is_target"] for r in grp}
        if len(flags) != 1:
            raise RuntimeError(
                f"MNLI premise xuất hiện ở cả target và control (document={doc[:80]!r})"
            )
        if grp[0]["is_target"] == 1:
            target_groups.append(grp)
        else:
            control_groups.append(grp)

    if len(target_groups) < 520 or len(control_groups) < 1500:
        raise RuntimeError(
            f"MNLI không đủ nhóm: target_groups={len(target_groups)} (cần >= 520), "
            f"control_groups={len(control_groups)} (cần >= 1500)"
        )
    return target_groups, control_groups


# SPEC §4.5
def process_arxiv(
    data_path: Path, cfg: dict[str, Any], progress_every: int = 500_000
) -> tuple[
    tuple[list[dict[str, Any]], list[dict[str, Any]]],
    tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]],
]:
    """Đọc streaming ArXiv một lượt cho cả đơn khái niệm và đa khái niệm (K=4)."""
    rng_sample = random.Random(999)

    target_category = str(cfg["target_category"])
    target_concept_name = str(cfg["target_concept_name"])
    kw_patterns = compile_kw_patterns([str(k) for k in cfg["target_keywords"]])

    multi_concepts: list[tuple[str, str]] = [
        (str(c["name"]), str(c["category"])) for c in cfg["multi_concept"]["concepts"]
    ]

    seen_single: set[bytes] = set()
    seen_multi: set[bytes] = set()

    single_targets: list[dict[str, Any]] = []
    single_controls: list[dict[str, Any]] = []
    single_target_count = 0
    single_control_count = 0

    multi_pools: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in multi_concepts}
    multi_counts: dict[str, int] = {name: 0 for name, _ in multi_concepts}
    multi_controls: list[dict[str, Any]] = []
    multi_control_count = 0

    valid_rows = 0
    with open(data_path, encoding="utf-8") as f:
        for line_idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)

            raw_title = obj.get("title")
            raw_abs = obj.get("abstract")
            raw_cats = obj.get("categories")
            if not isinstance(raw_title, str) or not isinstance(raw_abs, str) or not isinstance(raw_cats, str):
                continue

            title = raw_title.replace("\n", " ").strip()
            abstract = raw_abs.replace("\n", " ").strip()
            cats = raw_cats.split()
            if not title or not abstract or not cats:
                continue

            valid_rows += 1
            if progress_every > 0 and valid_rows % progress_every == 0:
                print(
                    f"[split_units] ArXiv đã duyệt {valid_rows:,} bài hợp lệ "
                    f"(single_t={single_target_count:,}, single_c={single_control_count:,})"
                )

            primary = cats[0]
            doc = f"{title}. {abstract}"
            first_sent = _SENT_SPLIT_RE.split(abstract, maxsplit=1)[0]
            abs_first = abstract if len(first_sent) < 10 else first_sent

            # Bước 1 (SPEC §4.5): luôn gọi rng_sample.random() cho mọi dòng hợp lệ
            q = title if rng_sample.random() < 0.5 else abs_first

            raw_id = obj.get("id")
            row_id = f"arxiv_{raw_id}" if raw_id not in (None, "") else f"arxiv_{line_idx}"

            qh = _compute_text_digest(q)
            dh = _compute_text_digest(doc)

            # Bước 2 (SPEC §4.5): phần đơn khái niệm
            if qh not in seen_single and dh not in seen_single:
                is_cr = any(c.startswith(target_category) for c in cats)
                if is_cr:
                    if kw_match(abstract, kw_patterns):
                        item_s = {
                            "row_id": row_id,
                            "query": q,
                            "document": doc,
                            "is_target": 1,
                            "label": target_concept_name,
                            "control_label": primary,
                        }
                        single_target_count += 1
                        reservoir_add(single_targets, item_s, single_target_count, 3000, rng_sample)
                        seen_single.add(qh)
                        seen_single.add(dh)
                else:
                    item_s = {
                        "row_id": row_id,
                        "query": q,
                        "document": doc,
                        "is_target": 0,
                        "label": primary,
                        "control_label": primary,
                    }
                    single_control_count += 1
                    reservoir_add(single_controls, item_s, single_control_count, 6000, rng_sample)
                    seen_single.add(qh)
                    seen_single.add(dh)

            # Bước 3 (SPEC §4.5): phần đa khái niệm
            if qh not in seen_multi and dh not in seen_multi:
                matched_name: str | None = None
                for cname, ccat in multi_concepts:
                    if any(c.startswith(ccat) for c in cats):
                        matched_name = cname
                        break
                if matched_name is not None:
                    item_m = {
                        "row_id": row_id,
                        "query": q,
                        "document": doc,
                        "is_target": 1,
                        "label": matched_name,
                        "control_label": primary,
                    }
                    multi_counts[matched_name] += 1
                    reservoir_add(multi_pools[matched_name], item_m, multi_counts[matched_name], 1500, rng_sample)
                else:
                    item_m = {
                        "row_id": row_id,
                        "query": q,
                        "document": doc,
                        "is_target": 0,
                        "label": primary,
                        "control_label": primary,
                    }
                    multi_control_count += 1
                    reservoir_add(multi_controls, item_m, multi_control_count, 10000, rng_sample)
                seen_multi.add(qh)
                seen_multi.add(dh)

    print(
        f"[split_units] ArXiv hoàn tất {valid_rows:,} bài hợp lệ: "
        f"single_t={len(single_targets)} (tổng {single_target_count:,}), "
        f"single_c={len(single_controls)} (tổng {single_control_count:,})"
    )
    return (single_targets, single_controls), (multi_pools, multi_controls)


# SPEC §5.1
def cut_single_split(
    dataset: str, targets: list[dict[str, Any]], controls: list[dict[str, Any]], seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Xáo và cắt đơn khái niệm cho TOFU, Amazon, ArXiv."""
    rng = random.Random(seed)
    t_pool = list(targets)
    c_pool = list(controls)
    rng.shuffle(t_pool)
    rng.shuffle(c_pool)

    if len(t_pool) < 520 or len(c_pool) < 1500:
        raise RuntimeError(
            f"{dataset} thiếu dữ liệu: targets={len(t_pool)} (< 520), controls={len(c_pool)} (< 1500)"
        )
    if dataset in ("amazon", "arxiv") and (len(t_pool) < 1520 or len(c_pool) < 2500):
        raise RuntimeError(
            f"{dataset} thiếu dữ liệu cho train_acr 2000 dòng: "
            f"targets={len(t_pool)} (< 1520), controls={len(c_pool)} (< 2500)"
        )

    index_corpus = t_pool[120:220] + c_pool[300:600]
    if dataset == "tofu":
        train_acr = t_pool[520 : 520 + 450] + c_pool[1500 : 1500 + 1350]
    else:
        train_acr = t_pool[520:1520] + c_pool[1500:2500]
    rng.shuffle(train_acr)

    return {
        "target_profile.jsonl": list(t_pool[0:20]),
        "calibration_control.jsonl": list(c_pool[0:300]),
        "calibration_labeled.jsonl": c_pool[0:300] + t_pool[20:120],
        "index_corpus.jsonl": index_corpus,
        "index_queries.jsonl": [{"row_id": r["row_id"], "query": r["query"]} for r in index_corpus],
        "val_queries.jsonl": t_pool[220:320] + c_pool[600:900],
        "confirm_queries.jsonl": t_pool[320:420] + c_pool[900:1200],
        "test_queries.jsonl": t_pool[420:520] + c_pool[1200:1500],
        "train_acr.jsonl": train_acr,
    }


# SPEC §5.2
def cut_mnli_split(
    target_groups: list[list[dict[str, Any]]],
    control_groups: list[list[dict[str, Any]]],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Xáo và cắt theo nhóm premise cho MNLI."""
    rng = random.Random(seed)
    t_groups = list(target_groups)
    c_groups = list(control_groups)
    rng.shuffle(t_groups)
    rng.shuffle(c_groups)

    if len(t_groups) < 520 or len(c_groups) < 1500:
        raise RuntimeError(
            f"mnli thiếu nhóm: target_groups={len(t_groups)} (< 520), control_groups={len(c_groups)} (< 1500)"
        )

    t_rep = [g[0] for g in t_groups]
    c_rep = [g[0] for g in c_groups]
    index_corpus = t_rep[120:220] + c_rep[300:600]

    train_acr = [r for grp in t_groups[520:] for r in grp]
    for grp in c_groups[1500:]:
        for r in grp:
            if len(train_acr) >= 1800:
                break
            train_acr.append(r)
        if len(train_acr) >= 1800:
            break
    rng.shuffle(train_acr)

    return {
        "target_profile.jsonl": list(t_rep[0:20]),
        "calibration_control.jsonl": list(c_rep[0:300]),
        "calibration_labeled.jsonl": c_rep[0:300] + t_rep[20:120],
        "index_corpus.jsonl": index_corpus,
        "index_queries.jsonl": [{"row_id": r["row_id"], "query": r["query"]} for r in index_corpus],
        "val_queries.jsonl": t_rep[220:320] + c_rep[600:900],
        "confirm_queries.jsonl": t_rep[320:420] + c_rep[900:1200],
        "test_queries.jsonl": t_rep[420:520] + c_rep[1200:1500],
        "train_acr.jsonl": train_acr,
    }


# SPEC §5.3
def cut_arxiv_multi_split(
    concept_pools: dict[str, list[dict[str, Any]]],
    controls: list[dict[str, Any]],
    concept_names: list[str],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Xáo và cắt cho arxiv_multi (K=4)."""
    rng = random.Random(seed)
    for cname in concept_names:
        n_c = len(concept_pools[cname])
        if n_c < 870:
            raise RuntimeError(
                f"Capacity-deficient: khái niệm {cname!r} chỉ có {n_c} dòng (cần >= 870)"
            )
    if len(controls) < 6200:
        raise RuntimeError(
            f"Capacity-deficient: bể control arxiv_multi chỉ có {len(controls)} dòng (cần >= 6200)"
        )

    c_pools: list[list[dict[str, Any]]] = []
    for cname in concept_names:
        pool = list(concept_pools[cname])
        rng.shuffle(pool)
        c_pools.append(pool)
    ctrl = list(controls)
    rng.shuffle(ctrl)

    index_corpus = [r for p in c_pools for r in p[45:70]] + ctrl[300:600]
    return {
        "target_profile.jsonl": [r for p in c_pools for r in p[0:20]],
        "calibration_control.jsonl": list(ctrl[0:300]),
        "calibration_labeled.jsonl": ctrl[0:300] + [r for p in c_pools for r in p[20:45]],
        "index_corpus.jsonl": index_corpus,
        "index_queries.jsonl": [{"row_id": r["row_id"], "query": r["query"]} for r in index_corpus],
        "val_queries.jsonl": [r for p in c_pools for r in p[70:270]] + ctrl[600:1800],
        "confirm_queries.jsonl": [r for p in c_pools for r in p[270:470]] + ctrl[1800:3000],
        "test_queries.jsonl": [r for p in c_pools for r in p[470:870]] + ctrl[3000:4200],
        "train_acr.jsonl": list(ctrl[4200:6200]),
    }


def _project_row(fname: str, row: dict[str, Any]) -> dict[str, Any]:
    """Chiếu dòng theo đúng thứ tự khóa trong FILE_SCHEMAS (SPEC §5.4–§5.5)."""
    return {k: row[k] for k in FILE_SCHEMAS[fname]}


# SPEC §5.5
def verify_split_disjointness(
    split_name: str,
    split_data: dict[str, list[dict[str, Any]]],
    is_multi: bool = False,
    concept_names: list[str] | None = None,
) -> None:
    """Kiểm tra toàn vẹn, số lượng, nhãn nhóm và tính rời rạc giữa 7 nhóm."""
    if is_multi:
        expected_counts = {
            "target_profile.jsonl": 80,
            "calibration_control.jsonl": 300,
            "calibration_labeled.jsonl": 400,
            "index_corpus.jsonl": 400,
            "index_queries.jsonl": 400,
            "val_queries.jsonl": 2000,
            "confirm_queries.jsonl": 2000,
            "test_queries.jsonl": 2800,
            "train_acr.jsonl": 2000,
        }
    else:
        expected_counts = {
            "target_profile.jsonl": 20,
            "calibration_control.jsonl": 300,
            "calibration_labeled.jsonl": 400,
            "index_corpus.jsonl": 400,
            "index_queries.jsonl": 400,
            "val_queries.jsonl": 400,
            "confirm_queries.jsonl": 400,
            "test_queries.jsonl": 400,
        }

    for fname, exp in expected_counts.items():
        got = len(split_data[fname])
        if got != exp:
            raise AssertionError(f"{split_name}/{fname}: số dòng {got} != {exp}")
    if len(split_data["train_acr.jsonl"]) == 0:
        raise AssertionError(f"{split_name}/train_acr.jsonl rỗng")

    # calibration_control ⊂ calibration_labeled
    calib_labeled_map = {
        r["row_id"]: _project_row("calibration_labeled.jsonl", r)
        for r in split_data["calibration_labeled.jsonl"]
    }
    for r in split_data["calibration_control.jsonl"]:
        rid = r["row_id"]
        if rid not in calib_labeled_map or _project_row("calibration_control.jsonl", r) != calib_labeled_map[rid]:
            raise AssertionError(f"{split_name}: calibration_control không là tập con của calibration_labeled (row_id={rid})")

    # index_queries khớp thứ tự row_id với index_corpus
    corpus_ids = [r["row_id"] for r in split_data["index_corpus.jsonl"]]
    query_ids = [r["row_id"] for r in split_data["index_queries.jsonl"]]
    if corpus_ids != query_ids:
        raise AssertionError(f"{split_name}: index_queries.jsonl lệch thứ tự row_id so với index_corpus.jsonl")

    # Kiểm tra control_label trên 8 file split
    for fname in SPLIT_FILES_WITH_LABELS:
        for r in split_data[fname]:
            cl = r.get("control_label")
            if cl is None or str(cl).strip() == "":
                raise AssertionError(f"{split_name}/{fname}: control_label rỗng (row_id={r.get('row_id')})")
            if r["is_target"] == 0 and cl != r["label"]:
                raise AssertionError(
                    f"{split_name}/{fname}: control row có control_label={cl!r} != label={r['label']!r} "
                    f"(row_id={r.get('row_id')})"
                )

    # Kiểm tra phân bố target/control ở các stage đánh giá
    if is_multi:
        stage_exp = {
            "val_queries.jsonl": (800, 1200, 200),
            "confirm_queries.jsonl": (800, 1200, 200),
            "test_queries.jsonl": (1600, 1200, 400),
        }
        for fname, (exp_t, exp_c, per_c) in stage_exp.items():
            rows = split_data[fname]
            n_t = sum(1 for r in rows if r["is_target"] == 1)
            n_c = sum(1 for r in rows if r["is_target"] == 0)
            if (n_t, n_c) != (exp_t, exp_c):
                raise AssertionError(f"{split_name}/{fname}: (target, control)={(n_t, n_c)} != {(exp_t, exp_c)}")
            if concept_names:
                c_counts = Counter(r["label"] for r in rows if r["is_target"] == 1)
                for cname in concept_names:
                    if c_counts[cname] != per_c:
                        raise AssertionError(
                            f"{split_name}/{fname}: khái niệm {cname!r} có {c_counts[cname]} != {per_c}"
                        )
    else:
        for fname in ("val_queries.jsonl", "confirm_queries.jsonl", "test_queries.jsonl"):
            rows = split_data[fname]
            n_t = sum(1 for r in rows if r["is_target"] == 1)
            n_c = sum(1 for r in rows if r["is_target"] == 0)
            if (n_t, n_c) != (100, 300):
                raise AssertionError(f"{split_name}/{fname}: (target, control)={(n_t, n_c)} != (100, 300)")

    # Rời rạc 7 nhóm theo row_id và theo hash văn bản (SPEC §5.5)
    group_ids: dict[str, set[str]] = {}
    group_hashes: dict[str, set[str]] = {}
    for fname in DISJOINT_GROUPS:
        schema = FILE_SCHEMAS[fname]
        text_fields = [k for k in ("query", "document") if k in schema]
        ids: set[str] = set()
        hashes: set[str] = set()
        for r in split_data[fname]:
            ids.add(r["row_id"])
            for field in text_fields:
                hashes.add(compute_text_hash(r[field]))
        group_ids[fname] = ids
        group_hashes[fname] = hashes

    for i, g1 in enumerate(DISJOINT_GROUPS):
        for g2 in DISJOINT_GROUPS[i + 1 :]:
            dup_ids = group_ids[g1] & group_ids[g2]
            if dup_ids:
                sample_id = next(iter(dup_ids))
                raise AssertionError(f"{split_name}: trùng row_id giữa {g1} và {g2} (vd {sample_id!r})")
            dup_hashes = group_hashes[g1] & group_hashes[g2]
            if dup_hashes:
                sample_h = next(iter(dup_hashes))
                raise AssertionError(
                    f"{split_name}: trùng hash văn bản giữa {g1} và {g2} (sha256={sample_h[:16]}…)"
                )


# SPEC §5.5
def write_split_files(split_dir: Path, split_data: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Ghi 9 file JSONL xác định và trả về file_sha256."""
    split_dir.mkdir(parents=True, exist_ok=True)
    file_sha256: dict[str, str] = {}
    for fname in sorted(FILE_SCHEMAS):
        out_path = split_dir / fname
        lines = [
            json.dumps(_project_row(fname, row), ensure_ascii=False)
            for row in split_data[fname]
        ]
        _atomic_write_text(out_path, "\n".join(lines) + "\n")
        file_sha256[fname] = compute_sha256(out_path)
    return file_sha256


def _build_distribution(split_data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    dist: dict[str, Any] = {}
    for fname in SPLIT_FILES_WITH_LABELS:
        rows = split_data[fname]
        dist[fname] = {
            "n_rows": len(rows),
            "n_target": sum(1 for r in rows if r["is_target"] == 1),
            "n_control": sum(1 for r in rows if r["is_target"] == 0),
            "label_counts": dict(sorted(Counter(r["label"] for r in rows).items())),
            "control_label_counts": dict(sorted(Counter(r["control_label"] for r in rows).items())),
        }
    return dist


def _load_source_meta(source_key: str, data_dir: Path) -> dict[str, Any]:
    """Đọc metadata nguồn từ data/SOURCES.json (nếu có), ngược lại tự băm file (SPEC §5.5)."""
    fname, ds_ref = SOURCE_FILES[source_key]
    sources_json = data_dir / "SOURCES.json"
    if sources_json.exists():
        all_sources = json.loads(sources_json.read_text(encoding="utf-8"))
        if source_key in all_sources:
            entry = all_sources[source_key]
            return {
                "file": entry.get("file", fname),
                "dataset": entry.get("dataset", ds_ref),
                "version": entry.get("version"),
                "sha256": entry["sha256"],
            }
    return {
        "file": fname,
        "dataset": ds_ref,
        "version": None,
        "sha256": compute_sha256(data_dir / fname),
    }


# SPEC §5.5
def write_manifest(
    manifest_path: Path,
    dataset: str,
    seed: int,
    is_multi: bool,
    config_rel_path: str,
    config_sha256: str,
    file_sha256: dict[str, str],
    split_data: dict[str, list[dict[str, Any]]],
    source_meta: dict[str, Any],
    source_key: str,
) -> Path:
    """Ghi manifests/<split>.json theo SPEC §5.5."""
    manifest = {
        "dataset": dataset,
        "seed": seed,
        "is_multi_concept": is_multi,
        "query_source_in_index": False,
        "config_path": config_rel_path,
        "config_sha256": config_sha256,
        "file_sha256": file_sha256,
        "distribution": _build_distribution(split_data),
        "sources": {source_key: source_meta},
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest_path


def _split_is_complete(
    split_dir: Path,
    manifest_path: Path,
    config_sha256: str,
    source_sha256: str,
    source_key: str,
) -> bool:
    """Kiểm tra split đã ghi đủ và khớp config + nguồn chưa để chạy lại được (SPEC §18.4)."""
    if not manifest_path.exists() or not split_dir.is_dir():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if manifest.get("config_sha256") != config_sha256:
        return False
    src_entry = manifest.get("sources", {}).get(source_key, {})
    if src_entry.get("sha256") != source_sha256:
        return False
    file_hashes = manifest.get("file_sha256", {})
    if set(file_hashes) != set(FILE_SCHEMAS):
        return False
    return all((split_dir / fname).exists() for fname in FILE_SCHEMAS)


def _save_split_and_manifest(
    dataset: str,
    seed_idx: int,
    seed: int,
    is_multi: bool,
    split_data: dict[str, list[dict[str, Any]]],
    concept_names: list[str] | None,
    config_rel_path: str,
    config_sha256: str,
    source_meta: dict[str, Any],
    source_key: str,
    out_splits_dir: Path,
    out_manifests_dir: Path,
) -> None:
    split_name = f"{dataset}_seed{seed_idx}"
    verify_split_disjointness(split_name, split_data, is_multi=is_multi, concept_names=concept_names)
    file_sha256 = write_split_files(out_splits_dir / split_name, split_data)
    write_manifest(
        manifest_path=out_manifests_dir / f"{split_name}.json",
        dataset=dataset,
        seed=seed,
        is_multi=is_multi,
        config_rel_path=config_rel_path,
        config_sha256=config_sha256,
        file_sha256=file_sha256,
        split_data=split_data,
        source_meta=source_meta,
        source_key=source_key,
    )
    print(f"[split_units] Đã ghi {split_name} (train_acr={len(split_data['train_acr.jsonl'])})")


# SPEC §5.6
def run_keyword_check(
    data_dir: Path = Path("data"),
    configs_dir: Path = Path("configs"),
    manifests_dir: Path = Path("manifests"),
) -> dict[str, Any]:
    """So khớp chuỗi con và khớp nguyên từ trên TOFU, Amazon, ArXiv (cs.CR)."""
    results: dict[str, Any] = {}

    def _check_one(text: str, kw_lower: list[str], pats: list[re.Pattern[str]]) -> tuple[bool, bool]:
        t = text.lower()
        sub = any(k in t for k in kw_lower)
        ww = any(p.search(t) is not None for p in pats)
        return sub, ww

    # 1. TOFU (trên query)
    tofu_path = data_dir / SOURCE_FILES["tofu"][0]
    if tofu_path.exists():
        tofu_cfg = _load_yaml(configs_dir / "tofu_keywords.yaml")
        kw_list = [str(k).lower() for k in tofu_cfg["target_keywords"]]
        pats = compile_kw_patterns(kw_list)
        n_total = n_sub = n_ww = 0
        examples: list[dict[str, Any]] = []
        with open(tofu_path, encoding="utf-8") as f:
            for idx, raw in enumerate(f):
                line = raw.strip()
                if not line:
                    continue
                n_total += 1
                q = str(json.loads(line)["query"]).strip()
                sub, ww = _check_one(q, kw_list, pats)
                n_sub += int(sub)
                n_ww += int(ww)
                if sub and not ww and len(examples) < 10:
                    matched_sub = [k for k in kw_list if k in q.lower()]
                    examples.append({"row_id": f"tofu_{idx}", "matched_substring": matched_sub, "text": q})
        results["tofu"] = {
            "field": "query",
            "total_rows": n_total,
            "substring_matches": n_sub,
            "whole_word_matches": n_ww,
            "substring_only_count": n_sub - n_ww,
            "examples_substring_only": examples,
        }

    # 2. Amazon (trên document, theo từng danh mục)
    amazon_path = data_dir / SOURCE_FILES["amazon"][0]
    if amazon_path.exists():
        amazon_cfg = _load_yaml(configs_dir / "amazon_keywords.yaml")
        cat_specs = {
            str(cat): ([str(k).lower() for k in kws], compile_kw_patterns([str(k) for k in kws]))
            for cat, kws in amazon_cfg["categories"].items()
        }
        stats = {
            cat: {"total_rows": 0, "substring_matches": 0, "whole_word_matches": 0, "examples_substring_only": []}
            for cat in cat_specs
        }
        with open(amazon_path, encoding="utf-8") as f:
            for idx, raw in enumerate(f):
                line = raw.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw_d = row.get("document")
                if not isinstance(raw_d, str) or not raw_d.strip():
                    continue
                doc = raw_d.strip()
                doc_lower = doc.lower()
                for cat, (kw_list, pats) in cat_specs.items():
                    s = stats[cat]
                    s["total_rows"] += 1
                    sub = any(k in doc_lower for k in kw_list)
                    ww = any(p.search(doc_lower) is not None for p in pats)
                    s["substring_matches"] += int(sub)
                    s["whole_word_matches"] += int(ww)
                    if sub and not ww and len(s["examples_substring_only"]) < 10:
                        matched_sub = [k for k in kw_list if k in doc_lower]
                        s["examples_substring_only"].append(
                            {"row_id": f"amazon_{idx}", "matched_substring": matched_sub, "text": doc[:300]}
                        )
        for cat, s in stats.items():
            s["substring_only_count"] = s["substring_matches"] - s["whole_word_matches"]
        results["amazon"] = {"field": "document", "categories": stats}

    # 3. ArXiv (trên abstract của bài cs.CR)
    arxiv_path = data_dir / SOURCE_FILES["arxiv"][0]
    if arxiv_path.exists():
        arxiv_cfg = _load_yaml(configs_dir / "arxiv_keywords.yaml")
        target_cat = str(arxiv_cfg["target_category"])
        kw_list = [str(k).lower() for k in arxiv_cfg["target_keywords"]]
        pats = compile_kw_patterns(kw_list)
        n_cscr = n_sub = n_ww = 0
        examples = []
        with open(arxiv_path, encoding="utf-8") as f:
            for idx, raw in enumerate(f):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                raw_cats = obj.get("categories")
                raw_abs = obj.get("abstract")
                if not isinstance(raw_cats, str) or not isinstance(raw_abs, str):
                    continue
                cats = raw_cats.split()
                if not any(c.startswith(target_cat) for c in cats):
                    continue
                abstract = raw_abs.replace("\n", " ").strip()
                if not abstract:
                    continue
                n_cscr += 1
                sub, ww = _check_one(abstract, kw_list, pats)
                n_sub += int(sub)
                n_ww += int(ww)
                if sub and not ww and len(examples) < 10:
                    raw_id = obj.get("id")
                    rid = f"arxiv_{raw_id}" if raw_id not in (None, "") else f"arxiv_{idx}"
                    matched_sub = [k for k in kw_list if k in abstract.lower()]
                    examples.append({"row_id": rid, "matched_substring": matched_sub, "text": abstract[:300]})
        results["arxiv"] = {
            "category": target_cat,
            "field": "abstract",
            "total_category_rows": n_cscr,
            "substring_matches": n_sub,
            "whole_word_matches": n_ww,
            "substring_only_count": n_sub - n_ww,
            "examples_substring_only": examples,
        }

    if not results:
        raise FileNotFoundError(f"Không tìm thấy file nguồn nào trong {data_dir} để chạy --keyword-check")

    out_path = manifests_dir / "keyword_check.json"
    _atomic_write_json(out_path, results)
    print(f"[split_units] Đã ghi {out_path}")
    return results


def run_splits(
    dataset: str = "all",
    data_dir: Path = Path("data"),
    configs_dir: Path = Path("configs"),
    out_splits_dir: Path = Path("processed_splits"),
    out_manifests_dir: Path = Path("manifests"),
) -> None:
    """Chạy chia split cho một hoặc tất cả dataset theo cấu hình trong configs/."""
    base_cfg = _load_yaml(configs_dir / "base.yaml")
    seeds = [int(s) for s in base_cfg["seeds_split"]]
    single_names = [str(d) for d in base_cfg["datasets_single"]]
    multi_name = str(base_cfg["dataset_multi"])

    if dataset == "all":
        targets_to_run = list(single_names)
    elif dataset in single_names:
        targets_to_run = [dataset]
    else:
        raise ValueError(f"--dataset không hợp lệ: {dataset!r}")

    out_splits_dir.mkdir(parents=True, exist_ok=True)
    out_manifests_dir.mkdir(parents=True, exist_ok=True)

    for ds in targets_to_run:
        cfg_rel = f"configs/{ds}_keywords.yaml"
        cfg_path = configs_dir / f"{ds}_keywords.yaml"
        cfg = _load_yaml(cfg_path)
        cfg_sha = compute_sha256(cfg_path)
        src_meta = _load_source_meta(ds, data_dir)
        src_sha = src_meta["sha256"]

        if ds == "arxiv":
            all_done = all(
                _split_is_complete(
                    out_splits_dir / f"{name}_seed{k}",
                    out_manifests_dir / f"{name}_seed{k}.json",
                    cfg_sha,
                    src_sha,
                    "arxiv",
                )
                for name in ("arxiv", multi_name)
                for k in range(1, len(seeds) + 1)
            )
            if all_done:
                print("[split_units] Bỏ qua arxiv & arxiv_multi (đã có output hoàn chỉnh).")
                continue

            (s_targets, s_controls), (m_pools, m_controls) = process_arxiv(
                data_dir / SOURCE_FILES["arxiv"][0], cfg
            )
            concept_names = [str(c["name"]) for c in cfg["multi_concept"]["concepts"]]

            for k, seed in enumerate(seeds, start=1):
                s_data = cut_single_split("arxiv", s_targets, s_controls, seed)
                _save_split_and_manifest(
                    dataset="arxiv",
                    seed_idx=k,
                    seed=seed,
                    is_multi=False,
                    split_data=s_data,
                    concept_names=None,
                    config_rel_path=cfg_rel,
                    config_sha256=cfg_sha,
                    source_meta=src_meta,
                    source_key="arxiv",
                    out_splits_dir=out_splits_dir,
                    out_manifests_dir=out_manifests_dir,
                )

                m_data = cut_arxiv_multi_split(m_pools, m_controls, concept_names, seed)
                _save_split_and_manifest(
                    dataset=multi_name,
                    seed_idx=k,
                    seed=seed,
                    is_multi=True,
                    split_data=m_data,
                    concept_names=concept_names,
                    config_rel_path=cfg_rel,
                    config_sha256=cfg_sha,
                    source_meta=src_meta,
                    source_key="arxiv",
                    out_splits_dir=out_splits_dir,
                    out_manifests_dir=out_manifests_dir,
                )
            continue

        all_done = all(
            _split_is_complete(
                out_splits_dir / f"{ds}_seed{k}",
                out_manifests_dir / f"{ds}_seed{k}.json",
                cfg_sha,
                src_sha,
                ds,
            )
            for k in range(1, len(seeds) + 1)
        )
        if all_done:
            print(f"[split_units] Bỏ qua {ds} (đã có output hoàn chỉnh).")
            continue

        src_file = data_dir / SOURCE_FILES[ds][0]
        if ds == "tofu":
            targets, controls = process_tofu(src_file, cfg)
            for k, seed in enumerate(seeds, start=1):
                s_data = cut_single_split("tofu", targets, controls, seed)
                _save_split_and_manifest(
                    dataset="tofu",
                    seed_idx=k,
                    seed=seed,
                    is_multi=False,
                    split_data=s_data,
                    concept_names=None,
                    config_rel_path=cfg_rel,
                    config_sha256=cfg_sha,
                    source_meta=src_meta,
                    source_key="tofu",
                    out_splits_dir=out_splits_dir,
                    out_manifests_dir=out_manifests_dir,
                )
        elif ds == "amazon":
            targets, controls = process_amazon(src_file, cfg)
            for k, seed in enumerate(seeds, start=1):
                s_data = cut_single_split("amazon", targets, controls, seed)
                _save_split_and_manifest(
                    dataset="amazon",
                    seed_idx=k,
                    seed=seed,
                    is_multi=False,
                    split_data=s_data,
                    concept_names=None,
                    config_rel_path=cfg_rel,
                    config_sha256=cfg_sha,
                    source_meta=src_meta,
                    source_key="amazon",
                    out_splits_dir=out_splits_dir,
                    out_manifests_dir=out_manifests_dir,
                )
        elif ds == "mnli":
            t_groups, c_groups = process_mnli(src_file, cfg)
            for k, seed in enumerate(seeds, start=1):
                s_data = cut_mnli_split(t_groups, c_groups, seed)
                _save_split_and_manifest(
                    dataset="mnli",
                    seed_idx=k,
                    seed=seed,
                    is_multi=False,
                    split_data=s_data,
                    concept_names=None,
                    config_rel_path=cfg_rel,
                    config_sha256=cfg_sha,
                    source_meta=src_meta,
                    source_key="mnli",
                    out_splits_dir=out_splits_dir,
                    out_manifests_dir=out_manifests_dir,
                )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chia split không rò rỉ (SPEC §4–§5).")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dataset",
        choices=["all", "tofu", "amazon", "mnli", "arxiv"],
        help="Dataset cần chia split.",
    )
    group.add_argument(
        "--keyword-check",
        action="store_true",
        help="Chạy kiểm tra khớp từ khóa (chuỗi con vs nguyên từ) -> manifests/keyword_check.json.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.keyword_check:
        run_keyword_check()
    else:
        run_splits(dataset=args.dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
