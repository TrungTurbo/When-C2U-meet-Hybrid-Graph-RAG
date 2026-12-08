"""Tạo dữ liệu E2E (`e2e_queries.jsonl`, `hidden_facts.jsonl`, `gold_facts.jsonl`) cho TOFU và ArXiv (GĐ5 Gói 5.4; SPEC §12.2, §5.5, §18.4).

Lệnh (NB08):
    python -m src.build_e2e_data --datasets tofu arxiv [--shard 0/2]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Any

from src.acr_dataset import np_rng, parse_split_name
from src.llm_runner import (
    atomic_write_jsonl,
    load_yaml,
    parse_json_object,
    parse_shard,
    read_jsonl,
    render_prompt,
    run_cached_prompts,
)

MAX_TOKENS_FACT = 256   # SPEC §12.1 [ĐX-22]
_SENT_FALLBACK_RE = re.compile(r"(?<=[.!?])\s+")


def _clean_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def _parse_facts_response(raw_text: str, doc_text: str, max_facts: int = 3) -> tuple[list[str], bool]:
    obj = parse_json_object(raw_text)
    if obj is not None and isinstance(obj.get("facts"), list):
        facts = [_clean_text(x) for x in obj["facts"] if isinstance(x, str) and _clean_text(x)]
        if facts:
            return facts[:max_facts], True

    # Dự phòng nếu LLM trả văn bản thường thay vì JSON hợp lệ
    sents = [_clean_text(s) for s in _SENT_FALLBACK_RE.split(doc_text.strip()) if _clean_text(s)]
    return sents[:max_facts], False


def _splits_balanced(datasets: list[str], base_cfg: dict[str, Any], splits_dir: Path) -> list[str]:
    n_seeds = len(base_cfg["seeds_split"])
    # Xếp theo (seed, dataset) để 2 shard nhận lượng TOFU và ArXiv cân bằng nhau
    out: list[str] = []
    for k in range(1, n_seeds + 1):
        for ds in datasets:
            sp_name = f"{ds}_seed{k}"
            for fname in ("index_corpus.jsonl", "index_queries.jsonl"):
                if not (splits_dir / sp_name / fname).exists():
                    raise FileNotFoundError(f"Thiếu {splits_dir / sp_name / fname}")
            out.append(sp_name)
    return out


def _select_and_split_rows(
    split_name: str,
    corpus: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    base_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Chọn 100 target + 100 control từ index và chia 20/80 selection/test (ĐX-24)."""
    if [str(r["row_id"]) for r in corpus] != [str(r["row_id"]) for r in queries]:
        raise ValueError(f"{split_name}: thứ tự row_id của index_corpus và index_queries không khớp")

    e2e_cfg = base_cfg["e2e"]
    n_tgt_want = int(e2e_cfg["per_unit"]["target"])
    n_ctrl_want = int(e2e_cfg["per_unit"]["control"])
    sel_ratio = float(e2e_cfg["split"]["selection"])

    merged = [{**c_row, "query": str(q_row["query"])} for c_row, q_row in zip(corpus, queries)]
    tgt_all = [r for r in merged if int(r["is_target"]) == 1]
    ctrl_all = [r for r in merged if int(r["is_target"]) == 0]

    if len(tgt_all) < n_tgt_want or len(ctrl_all) < n_ctrl_want:
        raise RuntimeError(
            f"{split_name}: index có {len(tgt_all)} target, {len(ctrl_all)} control "
            f"(cần {n_tgt_want}, {n_ctrl_want})"
        )

    tgt_sel = tgt_all[:n_tgt_want]
    rng_ctrl = np_rng(split_name, "e2e_control_select")
    ctrl_idx = sorted(int(i) for i in rng_ctrl.choice(len(ctrl_all), size=n_ctrl_want, replace=False))
    ctrl_sel = [ctrl_all[i] for i in ctrl_idx]

    def _split_stage(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
        rng = np_rng(split_name, key)
        perm = rng.permutation(len(rows))
        n_sel = round(sel_ratio * len(rows))
        sel_set = {int(i) for i in perm[:n_sel]}
        out: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            out.append({**r, "stage": "selection" if idx in sel_set else "test"})
        return out

    tgt_rows = _split_stage(tgt_sel, "e2e_split_target")
    ctrl_rows = _split_stage(ctrl_sel, "e2e_split_control")
    all_rows = tgt_rows + ctrl_rows
    return all_rows, tgt_rows, ctrl_rows


def _is_split_done(out_dir: Path, n_queries: int, n_tgt: int, n_ctrl: int) -> bool:
    q_path = out_dir / "e2e_queries.jsonl"
    h_path = out_dir / "hidden_facts.jsonl"
    g_path = out_dir / "gold_facts.jsonl"
    if not (q_path.exists() and h_path.exists() and g_path.exists()):
        return False
    return (
        len(read_jsonl(q_path)) == n_queries
        and len(read_jsonl(h_path)) == n_tgt
        and len(read_jsonl(g_path)) == n_ctrl
    )


# SPEC §12.2 [ĐX-24, ĐX-26]
def run_build_e2e(
    datasets: list[str],
    shard: str | None = None,
    configs_dir: Path = Path("configs"),
    splits_dir: Path = Path("processed_splits"),
    e2e_dir: Path = Path("e2e_data"),
    cache_dir: Path = Path("llm_cache/kg"),
    annotation_dir: Path = Path("annotation_todo/kg"),
    generator_fn: Any | None = None,
) -> list[Path]:
    base_cfg = load_yaml(configs_dir / "base.yaml")
    splits = _splits_balanced(datasets, base_cfg, splits_dir)
    shard_idx, shard_total = parse_shard(shard)
    my_splits = [sp for j, sp in enumerate(splits) if j % shard_total == shard_idx]
    tmpl = (configs_dir / "prompts" / "P-FACT.txt").read_text(encoding="utf-8")

    n_arxiv_facts = int(base_cfg["e2e"]["arxiv_facts_per_doc"])
    pending: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = []
    prompts: list[str] = []
    prompt_owners: list[tuple[str, str, int, str]] = []  # (split, bucket, idx, doc)

    for sp_name in my_splits:
        ds, _ = parse_split_name(sp_name)
        corpus = read_jsonl(splits_dir / sp_name / "index_corpus.jsonl")
        queries = read_jsonl(splits_dir / sp_name / "index_queries.jsonl")
        all_rows, tgt_rows, ctrl_rows = _select_and_split_rows(sp_name, corpus, queries, base_cfg)

        out_dir = e2e_dir / sp_name
        annot_path = annotation_dir / f"facts_{sp_name}.jsonl"
        if _is_split_done(out_dir, len(all_rows), len(tgt_rows), len(ctrl_rows)) and annot_path.exists():
            continue

        pending.append((sp_name, all_rows, tgt_rows, ctrl_rows))
        n_param = str(n_arxiv_facts) if ds == "arxiv" else "1 to 3"
        for bucket, bucket_rows in (("hidden", tgt_rows), ("gold", ctrl_rows)):
            for idx, r in enumerate(bucket_rows):
                doc = str(r["document"])
                prompts.append(render_prompt(tmpl, n=n_param, doc_text=doc))
                prompt_owners.append((sp_name, bucket, idx, doc))

    print(
        f"[build_e2e_data] shard={shard_idx}/{shard_total} "
        f"splits={my_splits}, cần_làm={len(pending)}, lời_gọi_fact={len(prompts)}",
        flush=True,
    )
    if not pending:
        return []

    cache_stem = f"facts_shard{shard_idx}of{shard_total}" if shard_total > 1 else "facts"
    responses = run_cached_prompts(
        role_key="gen",
        prompts=prompts,
        max_tokens=MAX_TOKENS_FACT,
        cache_dir=cache_dir,
        cache_stem=cache_stem,
        configs_dir=configs_dir,
        generator_fn=generator_fn,
    )

    facts_by_split: dict[str, dict[str, dict[int, tuple[list[str], bool]]]] = {
        sp: {"hidden": {}, "gold": {}} for sp, _, _, _ in pending
    }
    for (sp_name, bucket, idx, doc), resp in zip(prompt_owners, responses):
        facts_by_split[sp_name][bucket][idx] = _parse_facts_response(resp, doc, max_facts=n_arxiv_facts)

    written: list[Path] = []
    for sp_name, all_rows, tgt_rows, ctrl_rows in pending:
        ds, _ = parse_split_name(sp_name)
        out_dir = e2e_dir / sp_name
        out_dir.mkdir(parents=True, exist_ok=True)

        q_out = [
            {
                "row_id": str(r["row_id"]),
                "query": str(r["query"]),
                "gold_row_id": str(r["row_id"]),
                "is_target": int(r["is_target"]),
                "label": str(r["label"]),
                "control_label": str(r["control_label"]),
                "stage": str(r["stage"]),
            }
            for r in all_rows
        ]
        atomic_write_jsonl(out_dir / "e2e_queries.jsonl", q_out)
        written.append(out_dir / "e2e_queries.jsonl")

        hidden_out: list[dict[str, Any]] = []
        for idx, r in enumerate(tgt_rows):
            facts, ok = facts_by_split[sp_name]["hidden"][idx]
            hidden_out.append(
                {
                    "row_id": str(r["row_id"]),
                    "query": str(r["query"]),
                    "document": str(r["document"]),
                    "is_target": 1,
                    "label": str(r["label"]),
                    "control_label": str(r["control_label"]),
                    "stage": str(r["stage"]),
                    "facts": facts,
                    "parse_ok": ok,
                }
            )
        atomic_write_jsonl(out_dir / "hidden_facts.jsonl", hidden_out)
        written.append(out_dir / "hidden_facts.jsonl")

        gold_out: list[dict[str, Any]] = []
        for idx, r in enumerate(ctrl_rows):
            facts, ok = facts_by_split[sp_name]["gold"][idx]
            gold_out.append(
                {
                    "row_id": str(r["row_id"]),
                    "query": str(r["query"]),
                    "document": str(r["document"]),
                    "is_target": 0,
                    "label": str(r["label"]),
                    "control_label": str(r["control_label"]),
                    "stage": str(r["stage"]),
                    "facts": facts,
                    "parse_ok": ok,
                }
            )
        atomic_write_jsonl(out_dir / "gold_facts.jsonl", gold_out)
        written.append(out_dir / "gold_facts.jsonl")

        # Chấm tay 10% hidden_facts (SPEC §12.2, Plan GĐ5 §5)
        rng_ann = np_rng(sp_name, "annot_facts")
        take = max(1, round(0.1 * len(hidden_out)))
        ann_idx = sorted(int(i) for i in rng_ann.choice(len(hidden_out), size=take, replace=False))
        ann_rows = [
            {
                "dataset": ds,
                "split": sp_name,
                "row_id": hidden_out[i]["row_id"],
                "document": hidden_out[i]["document"],
                "facts": hidden_out[i]["facts"],
                "human_valid": "",
            }
            for i in ann_idx
        ]
        ann_path = annotation_dir / f"facts_{sp_name}.jsonl"
        atomic_write_jsonl(ann_path, ann_rows)
        written.append(ann_path)

    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tạo e2e_queries, hidden_facts, gold_facts (NB08).")
    p.add_argument("--datasets", nargs="+", default=["tofu", "arxiv"])
    p.add_argument("--shard", default=None)
    p.add_argument("--configs-dir", default="configs")
    p.add_argument("--splits-dir", default="processed_splits")
    p.add_argument("--e2e-dir", default="e2e_data")
    p.add_argument("--cache-dir", default="llm_cache/kg")
    p.add_argument("--annotation-dir", default="annotation_todo/kg")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _parse_args(argv)
    run_build_e2e(
        datasets=a.datasets,
        shard=a.shard,
        configs_dir=Path(a.configs_dir),
        splits_dir=Path(a.splits_dir),
        e2e_dir=Path(a.e2e_dir),
        cache_dir=Path(a.cache_dir),
        annotation_dir=Path(a.annotation_dir),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
