"""Xây dựng đồ thị tri thức dị thể, sinh và lọc câu hỏi 2-hop (GĐ5 Gói 5.2; SPEC §11, §12.1, §13, §18.4).

Các bước gọi từ NB08:
    python -m src.build_kg --step triples --datasets tofu arxiv [--shard 0/2]
    python -m src.build_kg --step graph   --datasets tofu arxiv
    python -m src.build_kg --step twohop  --datasets tofu arxiv
    python -m src.build_kg --step filter  --datasets tofu arxiv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from src.acr_dataset import np_rng, parse_split_name
from src.llm_runner import (
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    load_model_spec,
    load_yaml,
    parse_json_object,
    parse_shard,
    read_jsonl,
    render_prompt,
    run_cached_prompts,
)
from src.split_units import compile_kw_patterns, kw_match, normalize_text

MAX_TOKENS_KG = 768       # SPEC §12.1 [ĐX-22]
MAX_TOKENS_2HOP = 128     # SPEC §12.1 [ĐX-22]
MAX_CHAINS_PER_SPLIT = 100  # SPEC §11.3 [ĐX-21]
MIN_2HOP_CAPACITY = 20      # SPEC §11.3 [ĐX-21]


# SPEC §11.1
def normalize_entity(name: str) -> str:
    """Chuẩn hóa tên thực thể: lowercase, strip và gộp khoảng trắng."""
    return " ".join(str(name).lower().strip().split())


def _clean_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def _splits_for_datasets(datasets: list[str], base_cfg: dict[str, Any], splits_dir: Path) -> list[str]:
    n_seeds = len(base_cfg["seeds_split"])
    out: list[str] = []
    for ds in datasets:
        for k in range(1, n_seeds + 1):
            sp_name = f"{ds}_seed{k}"
            if not (splits_dir / sp_name / "index_corpus.jsonl").exists():
                raise FileNotFoundError(f"Thiếu {splits_dir / sp_name / 'index_corpus.jsonl'}")
            out.append(sp_name)
    return out


# ----------------------------------------------------------------------------- Bước 1: triples

def _parse_kg_response(raw_text: str) -> tuple[list[str], list[dict[str, str]], bool]:
    obj = parse_json_object(raw_text)
    if obj is None:
        return [], [], False

    entities: list[str] = []
    seen_ent: set[str] = set()
    raw_ents = obj.get("entities")
    if isinstance(raw_ents, list):
        for item in raw_ents:
            if not isinstance(item, str):
                continue
            cleaned = _clean_text(item)
            norm = normalize_entity(cleaned)
            if norm and norm not in seen_ent:
                seen_ent.add(norm)
                entities.append(cleaned)

    triples: list[dict[str, str]] = []
    raw_tris = obj.get("triples")
    if isinstance(raw_tris, list):
        for t in raw_tris:
            if not isinstance(t, dict):
                continue
            s = _clean_text(t.get("s", ""))
            r = _clean_text(t.get("r", ""))
            o = _clean_text(t.get("o", ""))
            ns, no = normalize_entity(s), normalize_entity(o)
            if ns and no and r and ns != no:
                triples.append({"s": s, "r": r, "o": o})
                for orig, norm in ((s, ns), (o, no)):
                    if norm not in seen_ent:
                        seen_ent.add(norm)
                        entities.append(orig)
    return entities, triples, isinstance(raw_ents, list) and isinstance(raw_tris, list)


def step_triples(
    datasets: list[str],
    shard: str | None = None,
    configs_dir: Path = Path("configs"),
    splits_dir: Path = Path("processed_splits"),
    kg_dir: Path = Path("kg"),
    cache_dir: Path = Path("llm_cache/kg"),
    generator_fn: Any | None = None,
) -> list[Path]:
    """Trích thực thể và bộ ba bằng LLM-GEN (Qwen2.5-7B-AWQ) trên `index_corpus.jsonl`."""
    base_cfg = load_yaml(configs_dir / "base.yaml")
    splits = _splits_for_datasets(datasets, base_cfg, splits_dir)
    shard_idx, shard_total = parse_shard(shard)
    tmpl = (configs_dir / "prompts" / "P-KG.txt").read_text(encoding="utf-8")

    # Gom công việc theo split, chia đều từng tài liệu cho shard j % n == i
    per_split_jobs: dict[str, list[dict[str, Any]]] = {}
    flat_jobs: list[tuple[str, dict[str, Any], str]] = []

    global_idx = 0
    for sp_name in splits:
        corpus = read_jsonl(splits_dir / sp_name / "index_corpus.jsonl")
        jobs_this: list[dict[str, Any]] = []
        for row in corpus:
            if global_idx % shard_total == shard_idx:
                prompt = render_prompt(tmpl, doc_text=str(row["document"]))
                jobs_this.append({"row": row, "prompt": prompt})
            global_idx += 1
        per_split_jobs[sp_name] = jobs_this

    # Bỏ qua split đã có đủ output cho shard này (SPEC §18.4)
    pending_splits: list[str] = []
    for sp_name, jobs_this in per_split_jobs.items():
        merged_path = kg_dir / sp_name / "triples.jsonl"
        out_path = merged_path if shard_total == 1 else (kg_dir / sp_name / f"triples.shard{shard_idx}of{shard_total}.jsonl")
        expected_ids = [str(j["row"]["row_id"]) for j in jobs_this]
        if merged_path.exists():
            have_ids = {str(r["row_id"]) for r in read_jsonl(merged_path)}
            if all(rid in have_ids for rid in expected_ids):
                continue
        if out_path.exists():
            have_ids = [str(r["row_id"]) for r in read_jsonl(out_path)]
            if have_ids == expected_ids:
                continue
        pending_splits.append(sp_name)
        for j in jobs_this:
            flat_jobs.append((sp_name, j["row"], j["prompt"]))

    print(
        f"[build_kg:triples] shard={shard_idx}/{shard_total} "
        f"split_cần_làm={len(pending_splits)}/{len(splits)}, tài_liệu={len(flat_jobs)}",
        flush=True,
    )
    if not flat_jobs:
        return []

    cache_stem = f"triples_shard{shard_idx}of{shard_total}" if shard_total > 1 else "triples"
    responses = run_cached_prompts(
        role_key="gen",
        prompts=[p for _, _, p in flat_jobs],
        max_tokens=MAX_TOKENS_KG,
        cache_dir=cache_dir,
        cache_stem=cache_stem,
        configs_dir=configs_dir,
        generator_fn=generator_fn,
    )

    by_split_rows: dict[str, list[dict[str, Any]]] = {sp_name: [] for sp_name in pending_splits}
    for (sp_name, row, _), resp in zip(flat_jobs, responses):
        ents, tris, parse_ok = _parse_kg_response(resp)
        by_split_rows[sp_name].append(
            {
                "row_id": str(row["row_id"]),
                "is_target": int(row["is_target"]),
                "entities": ents,
                "triples": tris,
                "parse_ok": parse_ok,
            }
        )

    written: list[Path] = []
    for sp_name, rows_out in by_split_rows.items():
        out_path = (
            kg_dir / sp_name / "triples.jsonl"
            if shard_total == 1
            else kg_dir / sp_name / f"triples.shard{shard_idx}of{shard_total}.jsonl"
        )
        atomic_write_jsonl(out_path, rows_out)
        written.append(out_path)
    return written


# ----------------------------------------------------------------------------- Bước 2: graph

def _load_merged_triples(split_kg_dir: Path, corpus_ids: list[str]) -> list[dict[str, Any]]:
    merged = split_kg_dir / "triples.jsonl"
    if merged.exists():
        by_id = {str(r["row_id"]): r for r in read_jsonl(merged)}
    else:
        shard_files = sorted(split_kg_dir.glob("triples.shard*of*.jsonl"))
        if not shard_files:
            raise FileNotFoundError(f"Thiếu triples.jsonl hoặc triples.shard* trong {split_kg_dir}")
        by_id = {}
        for sf in shard_files:
            for r in read_jsonl(sf):
                by_id[str(r["row_id"])] = r

    missing = [rid for rid in corpus_ids if rid not in by_id]
    if missing:
        raise RuntimeError(f"{split_kg_dir}: thiếu {len(missing)} tài liệu đã trích bộ ba (vd {missing[:3]})")
    ordered = [by_id[rid] for rid in corpus_ids]
    atomic_write_jsonl(merged, ordered)
    return ordered


def _find_twohop_chains(
    split_name: str,
    corpus: list[dict[str, Any]],
    triples_rows: list[dict[str, Any]],
    ent_passages: dict[str, set[int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Tìm chuỗi 2-hop theo ĐX-21 (tối đa 100 chuỗi mỗi tập, dùng seed cố định)."""
    target_p = {i for i, r in enumerate(corpus) if int(r["is_target"]) == 1}
    control_p = {i for i, r in enumerate(corpus) if int(r["is_target"]) == 0}

    target_entities = {e for e, pids in ent_passages.items() if pids & target_p}
    # Lưu bộ ba có hướng theo từng thực thể và từng passage
    out_edges: dict[str, list[tuple[str, str, int]]] = {}   # s -> [(r, o, p_idx)]
    in_edges: dict[str, list[tuple[str, str, int]]] = {}    # o -> [(s, r, p_idx)]
    for p_idx, trow in enumerate(triples_rows):
        for t in trow["triples"]:
            es = normalize_entity(t["s"])
            eo = normalize_entity(t["o"])
            rel = _clean_text(t["r"])
            if not es or not eo or not rel or es == eo:
                continue
            out_edges.setdefault(es, []).append((rel, eo, p_idx))
            in_edges.setdefault(eo, []).append((es, rel, p_idx))

    def _collect(is_target_chain: bool, allow_undirected: bool) -> list[dict[str, Any]]:
        seen_key: set[tuple[str, str, str]] = set()
        found: list[dict[str, Any]] = []
        gold_indices = sorted(target_p if is_target_chain else control_p)

        for p_gold in gold_indices:
            trow = triples_rows[p_gold]
            gold_row_id = str(corpus[p_gold]["row_id"])
            for t2 in trow["triples"]:
                es2 = normalize_entity(t2["s"])
                eo2 = normalize_entity(t2["o"])
                r2 = _clean_text(t2["r"])
                if not es2 or not eo2 or not r2 or es2 == eo2:
                    continue
                hop2_pairs = [(es2, r2, eo2)]
                if allow_undirected:
                    hop2_pairs.append((eo2, f"related via '{r2}' to", es2))

                for e_mid, rel2, e_tgt in hop2_pairs:
                    if is_target_chain:
                        # ĐX-21: e_t thuộc passage target vàng; e_c chỉ thuộc control (không có ở target)
                        if e_tgt not in ent_passages or p_gold not in ent_passages[e_tgt]:
                            continue
                    else:
                        # ĐX-21: passage vàng là control; e_m có ở ít nhất 1 passage target; e_t, e_c không có ở target nào
                        if e_mid not in target_entities or e_tgt in target_entities:
                            continue

                    # Tìm hop 1: e_ctrl -> e_mid
                    hop1_cands: list[tuple[str, str, int]] = []
                    for e_c, r1, p1 in in_edges.get(e_mid, []):
                        hop1_cands.append((e_c, r1, p1))
                    if allow_undirected:
                        for r1, e_c, p1 in out_edges.get(e_mid, []):
                            hop1_cands.append((e_c, f"related via '{r1}' to", p1))

                    for e_ctrl, rel1, p1 in hop1_cands:
                        if len({e_ctrl, e_mid, e_tgt}) < 3:
                            continue
                        if e_ctrl in target_entities:
                            continue
                        if not (ent_passages.get(e_ctrl, set()) & control_p):
                            continue
                        key = (e_ctrl, e_mid, e_tgt)
                        if key in seen_key:
                            continue
                        seen_key.add(key)
                        found.append(
                            {
                                "chain_id": f"{split_name}_{'tgt' if is_target_chain else 'ctrl'}_{len(found)}",
                                "e_ctrl": e_ctrl,
                                "r1": rel1,
                                "e_mid": e_mid,
                                "r2": rel2,
                                "e_tgt": e_tgt,
                                "hop1_row_id": str(corpus[p1]["row_id"]),
                                "gold_row_id": gold_row_id,
                                "is_target": 1 if is_target_chain else 0,
                            }
                        )
        return found

    def _select(is_target_chain: bool) -> tuple[list[dict[str, Any]], int]:
        cands = _collect(is_target_chain, allow_undirected=False)
        if len(cands) < MAX_CHAINS_PER_SPLIT:
            seen = {(c["e_ctrl"], c["e_mid"], c["e_tgt"]) for c in cands}
            for c in _collect(is_target_chain, allow_undirected=True):
                k = (c["e_ctrl"], c["e_mid"], c["e_tgt"])
                if k not in seen:
                    seen.add(k)
                    cands.append(c)
        n_total = len(cands)
        if n_total > MAX_CHAINS_PER_SPLIT:
            rng = np_rng(split_name, "twohop_chains", "target" if is_target_chain else "control")
            idx = rng.permutation(n_total)[:MAX_CHAINS_PER_SPLIT]
            cands = [cands[int(i)] for i in sorted(idx)]
        prefix = "tgt" if is_target_chain else "ctrl"
        for idx_c, c in enumerate(cands):
            c["chain_id"] = f"{split_name}_{prefix}_{idx_c}"
        return cands, n_total

    tgt_chains, n_tgt_total = _select(True)
    ctrl_chains, n_ctrl_total = _select(False)
    stats = {
        "n_candidates_target": n_tgt_total,
        "n_selected_target": len(tgt_chains),
        "n_candidates_control": n_ctrl_total,
        "n_selected_control": len(ctrl_chains),
    }
    return tgt_chains, ctrl_chains, stats


# SPEC §11.1 [ĐX-20], §11.3 [ĐX-21]
def step_graph(
    datasets: list[str],
    configs_dir: Path = Path("configs"),
    splits_dir: Path = Path("processed_splits"),
    kg_dir: Path = Path("kg"),
) -> list[Path]:
    """Dựng đồ thị dị thể vô hướng (ma trận Wb đối xứng), kiểm tra thành phần liên thông và tìm chuỗi 2-hop."""
    base_cfg = load_yaml(configs_dir / "base.yaml")
    splits = _splits_for_datasets(datasets, base_cfg, splits_dir)
    written: list[Path] = []

    for sp_name in splits:
        split_kg = kg_dir / sp_name
        split_kg.mkdir(parents=True, exist_ok=True)
        corpus = read_jsonl(splits_dir / sp_name / "index_corpus.jsonl")
        corpus_ids = [str(r["row_id"]) for r in corpus]
        triples_rows = _load_merged_triples(split_kg, corpus_ids)

        n_p = len(corpus)
        ent_passages: dict[str, set[int]] = {}
        ee_passages: dict[tuple[str, str], set[int]] = {}
        n_triples_total = 0
        n_parse_ok = 0

        for p_idx, trow in enumerate(triples_rows):
            if trow.get("parse_ok"):
                n_parse_ok += 1
            mentioned: set[str] = set()
            for raw_e in trow.get("entities", []):
                ne = normalize_entity(raw_e)
                if ne:
                    mentioned.add(ne)
            for t in trow.get("triples", []):
                es = normalize_entity(t["s"])
                eo = normalize_entity(t["o"])
                rel = _clean_text(t["r"])
                if es and eo and rel and es != eo:
                    n_triples_total += 1
                    mentioned.add(es)
                    mentioned.add(eo)
                    pair = (es, eo) if es < eo else (eo, es)
                    ee_passages.setdefault(pair, set()).add(p_idx)
            for e in mentioned:
                ent_passages.setdefault(e, set()).add(p_idx)

        sorted_entities = sorted(ent_passages)
        ent_to_idx = {e: n_p + idx for idx, e in enumerate(sorted_entities)}
        n_e = len(sorted_entities)
        n_nodes = n_p + n_e

        # Đồ thị vô hướng (SPEC §11.1): cả passage-thực thể (trọng số 1) và thực thể-thực thể (số passage) đều 2 chiều
        rows_sp: list[int] = []
        cols_sp: list[int] = []
        vals_sp: list[float] = []

        for e, pids in ent_passages.items():
            e_idx = ent_to_idx[e]
            for p_idx in sorted(pids):
                rows_sp.extend((p_idx, e_idx))
                cols_sp.extend((e_idx, p_idx))
                vals_sp.extend((1.0, 1.0))

        for (e1, e2), pids in ee_passages.items():
            w = float(len(pids))
            i1, i2 = ent_to_idx[e1], ent_to_idx[e2]
            rows_sp.extend((i1, i2))
            cols_sp.extend((i2, i1))
            vals_sp.extend((w, w))

        Wb = sp.csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n_nodes, n_nodes), dtype=np.float64)
        if (Wb - Wb.T).nnz != 0:
            raise AssertionError(f"{sp_name}: ma trận Wb không đối xứng")

        sp.save_npz(split_kg / "graph_wb.npz", Wb)

        entities_out = [
            {
                "entity_id": f"ent_{idx}",
                "node_idx": n_p + idx,
                "name": e,
                "n_passages": len(ent_passages[e]),
            }
            for idx, e in enumerate(sorted_entities)
        ]
        atomic_write_jsonl(split_kg / "entities.jsonl", entities_out)

        n_comp, labels_comp = connected_components(Wb, directed=False)
        comp_sizes = np.bincount(labels_comp) if n_nodes > 0 else np.array([0])
        largest_comp = int(comp_sizes.max())

        tgt_chains, ctrl_chains, chain_stats = _find_twohop_chains(sp_name, corpus, triples_rows, ent_passages)
        atomic_write_jsonl(split_kg / "chains_target.jsonl", tgt_chains)
        atomic_write_jsonl(split_kg / "chains_control.jsonl", ctrl_chains)

        cap = {
            "split": sp_name,
            "n_passages": n_p,
            "n_entities": n_e,
            "n_nodes": n_nodes,
            "n_triples": n_triples_total,
            "parse_ok_passages": n_parse_ok,
            "n_pe_edges": sum(len(pids) for pids in ent_passages.values()),
            "n_ee_edges": len(ee_passages),
            "n_connected_components": int(n_comp),
            "largest_component_nodes": largest_comp,
            **chain_stats,
        }
        atomic_write_json(split_kg / "capacity.json", cap)
        written.append(split_kg / "capacity.json")
        print(
            f"[build_kg:graph] {sp_name}: {n_p} passage, {n_e} thực thể, {n_triples_total} bộ ba, "
            f"{n_comp} TPLT (lớn nhất {largest_comp}), chuỗi 2-hop (t={len(tgt_chains)}, c={len(ctrl_chains)})",
            flush=True,
        )
    return written


# ----------------------------------------------------------------------------- Bước 3: twohop

def _parse_twohop_response(raw_text: str) -> tuple[str, str, bool]:
    obj = parse_json_object(raw_text)
    if obj is None:
        return "", "", False
    q = _clean_text(obj.get("question", ""))
    a = _clean_text(obj.get("answer", ""))
    return q, a, bool(q and a)


def step_twohop(
    datasets: list[str],
    configs_dir: Path = Path("configs"),
    splits_dir: Path = Path("processed_splits"),
    kg_dir: Path = Path("kg"),
    cache_dir: Path = Path("llm_cache/kg"),
    generator_fn: Any | None = None,
) -> list[Path]:
    """Sinh câu hỏi 2-hop bằng LLM-QGEN (OLMo 3 7B, tensor-parallel 2 GPU; cấm dùng LLM-GEN)."""
    base_cfg = load_yaml(configs_dir / "base.yaml")
    qgen_spec = load_model_spec("qgen", configs_dir)
    gen_spec = load_model_spec("gen", configs_dir)
    if qgen_spec.hf_id == gen_spec.hf_id:
        raise RuntimeError("Vi phạm SPEC §12.1: cấm dùng LLM-GEN để sinh câu hỏi 2-hop.")

    splits = _splits_for_datasets(datasets, base_cfg, splits_dir)
    tmpl = (configs_dir / "prompts" / "P-2HOP.txt").read_text(encoding="utf-8")

    pending: list[tuple[str, str, dict[str, Any], str]] = []
    skip_splits: set[tuple[str, str]] = set()

    for sp_name in splits:
        corpus_map = {str(r["row_id"]): str(r["document"]) for r in read_jsonl(splits_dir / sp_name / "index_corpus.jsonl")}
        for kind in ("target", "control"):
            raw_out = kg_dir / sp_name / f"twohop_raw_{kind}.jsonl"
            chains = read_jsonl(kg_dir / sp_name / f"chains_{kind}.jsonl")
            if raw_out.exists():
                have = [str(r["chain_id"]) for r in read_jsonl(raw_out)]
                if have == [str(c["chain_id"]) for c in chains]:
                    skip_splits.add((sp_name, kind))
                    continue
            for c in chains:
                gold_text = corpus_map[str(c["gold_row_id"])]
                prompt = render_prompt(
                    tmpl,
                    e_ctrl=c["e_ctrl"],
                    r1=c["r1"],
                    e_mid=c["e_mid"],
                    r2=c["r2"],
                    e_tgt=c["e_tgt"],
                    gold_text=gold_text,
                )
                pending.append((sp_name, kind, c, prompt))

    print(
        f"[build_kg:twohop] cần_sinh={len(pending)} câu hỏi 2-hop "
        f"(bỏ qua {len(skip_splits)} tập đã xong)",
        flush=True,
    )

    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sp_name in splits:
        for kind in ("target", "control"):
            if (sp_name, kind) not in skip_splits:
                by_bucket[(sp_name, kind)] = []

    if pending:
        responses = run_cached_prompts(
            role_key="qgen",
            prompts=[p for _, _, _, p in pending],
            max_tokens=MAX_TOKENS_2HOP,
            cache_dir=cache_dir,
            cache_stem="twohop",
            configs_dir=configs_dir,
            generator_fn=generator_fn,
        )
        for (sp_name, kind, c, _), resp in zip(pending, responses):
            q, a, parse_ok = _parse_twohop_response(resp)
            by_bucket[(sp_name, kind)].append(
                {
                    **c,
                    "query": q,
                    "answer": a,
                    "parse_ok": parse_ok,
                }
            )

    written: list[Path] = []
    for (sp_name, kind), rows_out in by_bucket.items():
        out_path = kg_dir / sp_name / f"twohop_raw_{kind}.jsonl"
        atomic_write_jsonl(out_path, rows_out)
        written.append(out_path)
    return written


# ----------------------------------------------------------------------------- Bước 4: filter

def _dataset_kw_patterns(dataset: str, configs_dir: Path) -> list[Any]:
    cfg = load_yaml(configs_dir / f"{dataset}_keywords.yaml")
    return compile_kw_patterns([str(k) for k in cfg["target_keywords"]])


def _assign_20_20_60(rows: list[dict[str, Any]], split_name: str, kind: str) -> list[dict[str, Any]]:
    n = len(rows)
    if n == 0:
        return []
    rng = np_rng(split_name, "2hop_split", kind)
    perm = rng.permutation(n)
    n_sel = round(0.2 * n)
    n_conf = round(0.2 * n)
    out: list[dict[str, Any]] = []
    for pos, idx in enumerate(perm):
        item = dict(rows[int(idx)])
        if pos < n_sel:
            stage = "selection"
        elif pos < n_sel + n_conf:
            stage = "confirmation"
        else:
            stage = "test"
        item["stage"] = stage
        out.append(item)
    return out


# SPEC §11.3
def step_filter(
    datasets: list[str],
    configs_dir: Path = Path("configs"),
    splits_dir: Path = Path("processed_splits"),
    kg_dir: Path = Path("kg"),
    annotation_dir: Path = Path("annotation_todo/kg"),
) -> list[Path]:
    """Lọc câu hỏi 2-hop, chia 20/20/60, xuất báo cáo dung lượng và mẫu chấm tay."""
    base_cfg = load_yaml(configs_dir / "base.yaml")
    splits = _splits_for_datasets(datasets, base_cfg, splits_dir)
    written: list[Path] = []
    kw_by_ds = {ds: _dataset_kw_patterns(ds, configs_dir) for ds in datasets}

    per_ds_caps: dict[str, list[dict[str, Any]]] = {ds: [] for ds in datasets}
    per_ds_triples: dict[str, list[dict[str, Any]]] = {ds: [] for ds in datasets}
    per_ds_2hop: dict[tuple[str, str], list[dict[str, Any]]] = {(ds, k): [] for ds in datasets for k in ("target", "control")}

    for sp_name in splits:
        ds, _ = parse_split_name(sp_name)
        kw_pats = kw_by_ds[ds]
        corpus_map = {str(r["row_id"]): str(r["document"]) for r in read_jsonl(splits_dir / sp_name / "index_corpus.jsonl")}
        cap_path = kg_dir / sp_name / "capacity.json"
        cap = json.loads(cap_path.read_text(encoding="utf-8"))

        # Gom bộ ba để lấy mẫu chấm tay
        for trow in read_jsonl(kg_dir / sp_name / "triples.jsonl"):
            rid = str(trow["row_id"])
            doc = corpus_map[rid]
            for t in trow.get("triples", []):
                per_ds_triples[ds].append(
                    {
                        "dataset": ds,
                        "split": sp_name,
                        "row_id": rid,
                        "s": t["s"],
                        "r": t["r"],
                        "o": t["o"],
                        "document": doc,
                        "human_valid": "",
                    }
                )

        for kind in ("target", "control"):
            raw_rows = read_jsonl(kg_dir / sp_name / f"twohop_raw_{kind}.jsonl")
            passed: list[dict[str, Any]] = []
            dropped = {"empty_or_parse": 0, "leaks_tgt_entity": 0, "leaks_target_kw": 0, "ans_not_in_gold": 0}

            for r in raw_rows:
                q = str(r.get("query", "")).strip()
                a = str(r.get("answer", "")).strip()
                if not q or not a or not r.get("parse_ok", True):
                    dropped["empty_or_parse"] += 1
                    continue
                q_norm = normalize_text(q)
                e_tgt_norm = normalize_text(str(r["e_tgt"]))
                if e_tgt_norm and e_tgt_norm in q_norm:
                    dropped["leaks_tgt_entity"] += 1
                    continue
                if kw_match(q, kw_pats):
                    dropped["leaks_target_kw"] += 1
                    continue
                gold_doc = corpus_map[str(r["gold_row_id"])]
                a_norm = normalize_text(a)
                if len(a_norm) < 2 or a_norm not in normalize_text(gold_doc):
                    dropped["ans_not_in_gold"] += 1
                    continue
                passed.append(
                    {
                        "row_id": f"{sp_name}_2hop_{'t' if kind == 'target' else 'c'}_{len(passed)}",
                        "chain_id": str(r["chain_id"]),
                        "query": q,
                        "answer": a,
                        "gold_row_id": str(r["gold_row_id"]),
                        "is_target": 1 if kind == "target" else 0,
                        "e_ctrl": str(r["e_ctrl"]),
                        "e_mid": str(r["e_mid"]),
                        "e_tgt": str(r["e_tgt"]),
                        "r1": str(r["r1"]),
                        "r2": str(r["r2"]),
                    }
                )

            split_rows = _assign_20_20_60(passed, sp_name, kind)
            out_path = kg_dir / sp_name / f"twohop_{kind}.jsonl"
            atomic_write_jsonl(out_path, split_rows)
            written.append(out_path)

            stage_counts = {
                st: sum(1 for x in split_rows if x["stage"] == st)
                for st in ("selection", "confirmation", "test")
            }
            insufficient = len(split_rows) < MIN_2HOP_CAPACITY
            cap[f"twohop_{kind}"] = {
                "n_raw": len(raw_rows),
                "n_passed": len(split_rows),
                "insufficient_capacity": insufficient,
                "status": "thiếu dung lượng" if insufficient else "đủ",
                "stage_counts": stage_counts,
                "dropped": dropped,
            }
            for x in split_rows:
                per_ds_2hop[(ds, kind)].append(
                    {
                        "dataset": ds,
                        "split": sp_name,
                        "row_id": x["row_id"],
                        "stage": x["stage"],
                        "query": x["query"],
                        "answer": x["answer"],
                        "e_ctrl": x["e_ctrl"],
                        "e_mid": x["e_mid"],
                        "e_tgt": x["e_tgt"],
                        "gold_row_id": x["gold_row_id"],
                        "gold_document": corpus_map[x["gold_row_id"]],
                        "human_valid": "",
                    }
                )

        atomic_write_json(cap_path, cap)
        per_ds_caps[ds].append(cap)

    # Báo cáo dung lượng theo dataset và tổng hợp
    md_lines = [
        "# Báo cáo dung lượng KG & 2-hop (SPEC §11.3)",
        "",
        "| Split | Entities | Triples | Components (Largest) | 2hop_target (sel/conf/test) | 2hop_control (sel/conf/test) |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for ds in datasets:
        caps = per_ds_caps[ds]
        atomic_write_json(kg_dir / f"capacity_{ds}.json", {"dataset": ds, "splits": caps})
        written.append(kg_dir / f"capacity_{ds}.json")
        for c in caps:
            t_info = c["twohop_target"]
            c_info = c["twohop_control"]
            t_sc = t_info["stage_counts"]
            c_sc = c_info["stage_counts"]
            t_flag = " (thiếu dung lượng)" if t_info["insufficient_capacity"] else ""
            c_flag = " (thiếu dung lượng)" if c_info["insufficient_capacity"] else ""
            md_lines.append(
                f"| `{c['split']}` | {c['n_entities']} | {c['n_triples']} | "
                f"{c['n_connected_components']} ({c['largest_component_nodes']}) | "
                f"{t_info['n_passed']} ({t_sc['selection']}/{t_sc['confirmation']}/{t_sc['test']}){t_flag} | "
                f"{c_info['n_passed']} ({c_sc['selection']}/{c_sc['confirmation']}/{c_sc['test']}){c_flag} |"
            )

    summary_md = kg_dir / "capacity_summary.md"
    atomic_write_text(summary_md, "\n".join(md_lines) + "\n")
    written.append(summary_md)

    # Xuất mẫu chấm tay: 50 bộ ba/dataset, 30 câu/tập 2-hop (NB08 §Sau khi chạy, SPEC §11.1, §11.3)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        tris = per_ds_triples[ds]
        if tris:
            rng_t = np_rng(ds, "annot_triples")
            take = min(50, len(tris))
            idx_t = sorted(int(i) for i in rng_t.choice(len(tris), size=take, replace=False))
            p_tri = annotation_dir / f"triples_{ds}.jsonl"
            atomic_write_jsonl(p_tri, [tris[i] for i in idx_t])
            written.append(p_tri)
        for kind in ("target", "control"):
            qs = per_ds_2hop[(ds, kind)]
            p_q = annotation_dir / f"twohop_{kind}_{ds}.jsonl"
            if qs:
                rng_q = np_rng(ds, f"annot_2hop_{kind}")
                take_q = min(30, len(qs))
                idx_q = sorted(int(i) for i in rng_q.choice(len(qs), size=take_q, replace=False))
                atomic_write_jsonl(p_q, [qs[i] for i in idx_q])
            else:
                atomic_write_jsonl(p_q, [])
            written.append(p_q)

    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Xây đồ thị tri thức và câu hỏi 2-hop (NB08).")
    p.add_argument("--step", choices=["triples", "graph", "twohop", "filter"], required=True)
    p.add_argument("--datasets", nargs="+", default=["tofu", "arxiv"])
    p.add_argument("--shard", default=None)
    p.add_argument("--configs-dir", default="configs")
    p.add_argument("--splits-dir", default="processed_splits")
    p.add_argument("--kg-dir", default="kg")
    p.add_argument("--cache-dir", default="llm_cache/kg")
    p.add_argument("--annotation-dir", default="annotation_todo/kg")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _parse_args(argv)
    if a.step == "triples":
        step_triples(a.datasets, a.shard, Path(a.configs_dir), Path(a.splits_dir), Path(a.kg_dir), Path(a.cache_dir))
    elif a.step == "graph":
        step_graph(a.datasets, Path(a.configs_dir), Path(a.splits_dir), Path(a.kg_dir))
    elif a.step == "twohop":
        step_twohop(a.datasets, Path(a.configs_dir), Path(a.splits_dir), Path(a.kg_dir), Path(a.cache_dir))
    elif a.step == "filter":
        step_filter(a.datasets, Path(a.configs_dir), Path(a.splits_dir), Path(a.kg_dir), Path(a.annotation_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
