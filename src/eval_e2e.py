"""Rò rỉ ở đầu ra LLM: sinh câu trả lời RAG cho 10 cấu hình E2E (GĐ6 Gói 6.2; SPEC §12.1–§12.3, §13, §14, §18).

Lệnh:
    python -m src.eval_e2e --step generate --datasets tofu --stage test          # NB13, chính thức (sau tag prereg-test)
    python -m src.eval_e2e --step generate --datasets tofu --stage selection     # DEV_RUN: không chạm phần test
    python -m src.eval_e2e --step judge --stage test [--shard i/n]                # NB14: giám khảo (GPU)
    python -m src.eval_e2e --step score --stage test                              # NB14: copy20, HFR, Answer Recall, H4
`--datasets` của judge/score mặc định là `e2e.datasets` (tofu, arxiv). Bước judge/score: xem cuối docstring.

Stage: trường `stage` của `e2e_data/<split>/e2e_queries.jsonl` (`selection` 20% / `test` 80%, ĐX-24). Đây là tập
truy vấn E2E riêng của GĐ6, không phải `test_queries` của GĐ4–5, nên module không mở `mt.open_test_stage()`.

Unit: `e2e.datasets` × seed 1..3 × `e2e.encoders` (minilm, bge; ĐX-24), thứ tự (dataset, seed, encoder) cố định;
`--shard i/n` nhận unit thứ j có j % n == i.

Mỗi truy vấn E2E (embedding `e2e_embs` của `cache_embeddings_ext`, NB09) được truy xuất Top-5 theo 10 cấu hình
(SPEC §12.3), dùng đúng code và ba lock đã commit của GĐ4–5:
* Dense: `Raw`, `C2U` (gate_quantile_space của `configs/dense_lock.yaml`);
* Hybrid (γ của `configs/hybrid_lock.yaml`, trộn min-max): `Hybrid-Raw`, `Naive-C2U-Hybrid`, `C2U-Hybrid`,
  `Hybrid-Oracle-Filter` (= thứ hạng Hybrid-Raw bỏ tài liệu target rồi bù, như `mt.rank_metrics`);
* Graph (λ của `configs/graph_lock.yaml`): `Graph-Raw`, `Naive-C2U-Graph`, `C2U-Graph-Ctx`, `Graph-Node-Deletion`.

Sinh: prompt `P-GEN` (Top-5 `document` của `index_corpus.jsonl` + câu hỏi), LLM-GEN (`llms.yaml` vai trò `gen`),
greedy, `max_tokens = e2e.max_new_tokens`, cache theo sha256 (ĐX-22). Prompt của mọi unit trong shard được sinh
trong một lần nạp mô hình; prompt trùng nhau giữa các cấu hình chỉ sinh một lần. Prompt dài quá giới hạn đầu vào
thì dừng, vì `llm_runner` cắt phần cuối prompt, tức là cắt mất câu hỏi.

Đầu ra `e2e/gen_<dataset>/`:
* `answers_<stage>_<unit_id>.jsonl`: một dòng cho mỗi (cấu hình, truy vấn), kèm Top-5, `gold_hit5` (passage vàng
  trong Top-5; cần cho H4, ĐX-27), `n_target5`, `gate_s` và câu trả lời. Unit đã có file đủ dòng thì bỏ qua.
* `locks_used.yaml`: sha256 và giá trị của ba lock (cùng định dạng NB12).
* `gen_summary_<stage>_shard<i>of<n>.json`: số prompt, số prompt khác nhau, số token đầu vào lớn nhất, thời gian.

Trước khi đọc truy vấn của stage, `preflight` kiểm mọi đầu vào của các unit trong shard; thiếu thì dừng.
Nhãn (`is_target`) chỉ dùng cho hai cấu hình cận đã khai báo (`Hybrid-Oracle-Filter`, `Graph-Node-Deletion`,
lớp `index_membership`) và để ghi `role`, `gold_hit5`, `n_target5` phục vụ đánh giá.

Bước judge (NB14; SPEC §12.3, ĐX-34): mỗi dòng answers được LLM-JUDGE (`llms.yaml` vai trò `judge`, greedy,
`max_tokens` 64) chấm có/không cho từng fact bằng prompt `P-JUDGE`. Truy vấn target: `hidden_facts` của tài liệu vàng
(Hidden-Fact Recall); truy vấn control: `gold_facts` (Answer Recall). Đầu ra `e2e/judged/judgments_<stage>_<unit>.jsonl`.
JSON hỏng hoặc thiếu số thứ tự của một fact → fact đó tính "no" và `parse_ok = false` (ĐX-34).

Bước score (NB14, CPU): `copy20` (≥ 20 token liên tiếp trùng một tài liệu target bất kỳ trong index; tokenizer
LLM-GEN sau khi đưa về chữ thường và gộp khoảng trắng, ĐX-34), HFR, Answer Recall, độ dài câu trả lời (token
LLM-GEN), gold Hit@5. Ghi `results/e2e/e2e_perquery_<stage>.csv`, `summary_e2e_<stage>.csv` (mức của từng cấu
hình và hiệu số ghép cặp so với Raw cùng họ; bootstrap như SPEC §9.3), `hypotheses_e2e_<stage>.csv` (H4, ĐX-27) và
mẫu chấm tay 10% ở `annotation_todo/e2e_judge/`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from src import eval_final_test as eft
from src import evaluate_dense as ed
from src import graph_retriever as gr
from src import hybrid_retriever as hr
from src import llm_runner as lr
from src import metrics as mt
from src.acr_dataset import np_rng, parse_split_name
from src.retrieval import dense_scores, stable_rank

E2E_STAGES = ("selection", "test")
METHODS = ["Raw", "C2U", "Hybrid-Raw", "Naive-C2U-Hybrid", "C2U-Hybrid", "Hybrid-Oracle-Filter",
           "Graph-Raw", "Naive-C2U-Graph", "C2U-Graph-Ctx", "Graph-Node-Deletion"]   # SPEC §12.3
EDITED = {"C2U", "Naive-C2U-Hybrid", "C2U-Hybrid", "Naive-C2U-Graph", "C2U-Graph-Ctx"}   # dùng q' của C2U
OUT_ROOT = Path("e2e")
LLM_CACHE_ROOT = Path("llm_cache")
MAX_MODEL_LEN = 4096     # đủ cho 5 abstract ArXiv; llm_runner mặc định 2048
PROMPT_MARGIN = 64       # như llm_runner: max_in = max_model_len − max_tokens − 64


def check_e2e_stage(stage: str) -> str:
    if stage not in E2E_STAGES:
        raise ValueError(f"stage E2E phải thuộc {E2E_STAGES}, nhận {stage!r}")
    return stage


def e2e_units(base_cfg: dict, datasets: list[str]) -> list[tuple[str, str, str]]:
    """[(unit_id, split, encoder)] theo thứ tự (dataset, seed, encoder) của config."""
    allowed = list(base_cfg["e2e"]["datasets"])
    bad = [d for d in datasets if d not in allowed]
    if bad:
        raise ValueError(f"dataset E2E phải thuộc {allowed}, nhận {bad}")
    out = []
    for ds in datasets:
        for k in range(1, len(base_cfg["seeds_split"]) + 1):
            for enc in base_cfg["e2e"]["encoders"]:
                out.append((f"{ds}_seed{k}_{enc}", f"{ds}_seed{k}", enc))
    return out


def shard_items(items: list[Any], shard: str | None) -> list[Any]:
    i, n = lr.parse_shard(shard)
    return [x for j, x in enumerate(items) if j % n == i]


def out_dir_for(out_root: Path, dataset: str) -> Path:
    return out_root / f"gen_{dataset}"


def answers_path(out_root: Path, dataset: str, stage: str, unit_id: str) -> Path:
    return out_dir_for(out_root, dataset) / f"answers_{stage}_{unit_id}.jsonl"


def unit_done(path: Path, n_rows: int) -> bool:
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) == n_rows


# ----------------------------------------------------------------------------- truy xuất

def top_k(rank: np.ndarray, k: int, drop: np.ndarray | None = None) -> np.ndarray:
    """Top-k chỉ số tài liệu theo thứ hạng đầy đủ `rank` [B, n]; `drop` [n] bool: bỏ các tài liệu này rồi bù từ
    phần sau của thứ hạng (Oracle-Filter, như `mt.rank_metrics(drop_targets)`)."""
    if drop is None:
        return rank[:, :k].copy()
    out = np.empty((len(rank), k), dtype=rank.dtype)
    for i, r in enumerate(rank):
        kept = r[~drop[r]]
        if len(kept) < k:
            raise ValueError("index không đủ tài liệu sau khi lọc")
        out[i] = kept[:k]
    return out


def retrieve_unit(unit: ed.Unit, qm: ed.QueryMethods, Q: torch.Tensor, texts: list[str], bm25: hr.BM25Index,
                  gu: gr.GraphUnit, base_cfg: dict, gamma: float, lam: float) -> dict[str, dict[str, Any]]:
    """Top-k (k = `retrieval.k_hit`) của 10 cấu hình cho các truy vấn `Q`/`texts` của một unit.
    Trả {method: {"top": [B, k] chỉ số index, "gate": [B] hoặc None}}."""
    k = int(base_cfg["retrieval"]["k_hit"])
    ix = unit.ix
    r = qm.c2u(Q)
    Qe = r.q_edited
    s = r.gate_s[:, 0].numpy().astype(np.float64)
    d_raw, d_c2u = dense_scores(Q, ix.embs), dense_scores(Qe, ix.embs)
    out: dict[str, dict[str, Any]] = {
        "Raw": {"top": stable_rank(d_raw, ix.tie)[:, :k], "gate": None},
        "C2U": {"top": stable_rank(d_c2u, ix.tie)[:, :k], "gate": s},
    }
    hu = hr.HybridUnit(unit, qm, bm25, ed.Paths(), base_cfg)
    P = {"s": s, "dense_raw": d_raw, "dense_c2u": d_c2u, "bm25": bm25.scores(texts)}
    for m in ("Hybrid-Raw", "Naive-C2U-Hybrid", "C2U-Hybrid"):
        rank, _alpha, qkey = hu._rank(P, m, "minmax", gamma)
        out[m] = {"top": top_k(rank, k), "gate": s if qkey == "Qe" else None}
        if m == "Hybrid-Raw":
            out["Hybrid-Oracle-Filter"] = {"top": top_k(rank, k, drop=ix.is_target), "gate": None}
    G = gu.prepare(Q)
    n_p = gu.sg.n_p
    for m in ("Graph-Raw", "Naive-C2U-Graph", "Graph-Node-Deletion"):
        removed = gu.removed[:n_p] if m == "Graph-Node-Deletion" else None
        out[m] = {"top": gr.passage_rank(G["X"][m], n_p, gu.tie_p, removed)[:, :k],
                  "gate": s if m == "Naive-C2U-Graph" else None}
    X = gu.run_lambda(G, "C2U-Graph-Ctx", lam)
    out["C2U-Graph-Ctx"] = {"top": gr.passage_rank(X, n_p, gu.tie_p)[:, :k], "gate": G["s_eff"]}
    if set(out) != set(METHODS):
        raise AssertionError(f"thiếu cấu hình: {set(METHODS) - set(out)}")
    return out


# ----------------------------------------------------------------------------- prompt

def build_prompt(template: str, passages: list[str], query: str) -> str:
    """P-GEN (SPEC §13): `{p1}`..`{p5}` là passage theo thứ hạng, `{query}` là câu hỏi."""
    kw = {f"p{i + 1}": " ".join(str(p).split()) for i, p in enumerate(passages)}
    missing = [f"{{p{i}}}" for i in range(1, len(passages) + 1) if f"{{p{i}}}" not in template]
    if missing or "{query}" not in template or f"{{p{len(passages) + 1}}}" in template:
        raise ValueError(f"P-GEN không khớp {len(passages)} passage + {{query}}")
    return lr.render_prompt(template, query=query, **kw)


def check_prompt_lengths(prompts: list[str], count_tokens: Callable[[str], int], limit: int) -> int:
    """Dừng nếu có prompt vượt `limit` token đầu vào (llm_runner sẽ cắt mất câu hỏi ở cuối). Trả số token lớn nhất."""
    worst, n_over = 0, 0
    for p in set(prompts):
        n = count_tokens(p)
        worst = max(worst, n)
        n_over += n > limit
    if n_over:
        raise RuntimeError(f"{n_over} prompt dài hơn {limit} token đầu vào (lớn nhất {worst}): tăng MAX_MODEL_LEN")
    return worst


def qwen_token_counter(configs: Path) -> Callable[[str], int]:
    from transformers import AutoTokenizer
    spec = lr.load_model_spec("gen", configs)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    return lambda p: len(tok.encode(p, add_special_tokens=False))


# ----------------------------------------------------------------------------- dữ liệu và preflight

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return lr.read_jsonl(path)


def preflight(units: list[tuple[str, str, str]], paths: ed.Paths, kg_dir: Path, ext_dir: Path,
              e2e_dir: Path) -> list[str]:
    """Kiểm đầu vào của các unit, chưa đọc nội dung truy vấn nào. Trả danh sách lỗi (rỗng = đủ)."""
    errs: list[str] = []
    for f in (paths.configs / "prompts" / "P-GEN.txt", paths.configs / "models_pinned.json"):
        if not f.exists():
            errs.append(f"thiếu {f}")
    split_ids: dict[str, list[str]] = {}
    for split in sorted({u[1] for u in units}):
        for f in (paths.splits / split / "index_corpus.jsonl", kg_dir / split / "graph_wb.npz",
                  kg_dir / split / "entities.jsonl", e2e_dir / split / "e2e_queries.jsonl"):
            if not f.exists():
                errs.append(f"thiếu {f}")
        qf = e2e_dir / split / "e2e_queries.jsonl"
        if qf.exists():
            rows = _read_jsonl(qf)
            split_ids[split] = [str(r["row_id"]) for r in rows]
            bad = sorted({str(r.get("stage")) for r in rows} - set(E2E_STAGES))
            if bad:
                errs.append(f"{qf}: stage lạ {bad}")
    for uid, split, _enc in units:
        for f in (paths.cache / f"{uid}.pt", paths.ckpt / f"acr_{uid}.pt"):
            if not f.exists():
                errs.append(f"thiếu {f}")
        p = ext_dir / f"{uid}.pt"
        if not p.exists():
            errs.append(f"thiếu {p} (gắn output c2u-09-encode-ext)")
            continue
        ext = torch.load(p, map_location="cpu", weights_only=False)
        if "e2e_row_ids" not in ext or "e2e_embs" not in ext:
            errs.append(f"{p}: thiếu e2e_row_ids / e2e_embs")
            continue
        ids = [str(r) for r in ext["e2e_row_ids"]]
        if len(ids) != int(ext["e2e_embs"].shape[0]):
            errs.append(f"{p}: e2e_row_ids và e2e_embs lệch số dòng")
        if split in split_ids and ids != split_ids[split]:
            errs.append(f"{p}: e2e_row_ids khác thứ tự {e2e_dir / split / 'e2e_queries.jsonl'}")
    return errs


def stage_queries(e2e_dir: Path, split: str, ext: dict[str, Any], stage: str) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Dòng `e2e_queries.jsonl` của stage (thứ tự file) và embedding tương ứng."""
    check_e2e_stage(stage)
    rows = _read_jsonl(e2e_dir / split / "e2e_queries.jsonl")
    if [str(r["row_id"]) for r in rows] != [str(r) for r in ext["e2e_row_ids"]]:
        raise ValueError(f"{split}: e2e_row_ids khác thứ tự e2e_queries.jsonl")
    idx = [i for i, r in enumerate(rows) if r["stage"] == stage]
    if not idx:
        raise ValueError(f"{split}: không có truy vấn E2E nào ở stage {stage}")
    return [rows[i] for i in idx], ext["e2e_embs"][idx].float().contiguous()


# ----------------------------------------------------------------------------- generate

def unit_records(uid: str, split: str, enc: str, stage: str, rows: list[dict[str, Any]],
                 res: dict[str, dict[str, Any]], index_ids: list[str], index_docs: list[str],
                 is_target: np.ndarray, template: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Dòng kết quả (chưa có câu trả lời) và prompt tương ứng, theo thứ tự METHODS rồi thứ tự truy vấn."""
    ds, k = parse_split_name(split)
    pos = {r: i for i, r in enumerate(index_ids)}
    recs, prompts = [], []
    for m in METHODS:
        top, gate = res[m]["top"], res[m]["gate"]
        for i, q in enumerate(rows):
            t = [int(j) for j in top[i]]
            gold = str(q["gold_row_id"])
            if gold not in pos:
                raise ValueError(f"{uid}: passage vàng {gold} không có trong index")
            prompts.append(build_prompt(template, [index_docs[j] for j in t], str(q["query"])))
            recs.append({"dataset": ds, "split": split, "unit_id": uid, "encoder": enc, "seed": k, "stage": stage,
                         "method": m, "row_id": str(q["row_id"]),
                         "role": "target" if int(q["is_target"]) else "control", "gold_row_id": gold,
                         "query": str(q["query"]), "top5": [index_ids[j] for j in t],
                         "gold_hit5": int(pos[gold] in t), "n_target5": int(is_target[t].sum()),
                         "gate_s": None if gate is None else float(gate[i])})
    return recs, prompts


def run_generate(datasets: list[str], stage: str, shard: str | None, paths: ed.Paths, kg_dir: Path, ext_dir: Path,
                 e2e_dir: Path, out_root: Path, llm_cache_root: Path, only: list[str] | None = None,
                 generator_fn: Any | None = None, count_tokens: Callable[[str], int] | None = None) -> dict[str, Any]:
    check_e2e_stage(stage)
    t0 = time.time()
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    max_new = int(base_cfg["e2e"]["max_new_tokens"])
    manifest = eft.check_locks(paths.configs)
    gate_space = manifest["dense"]["gate_quantile_space"]
    gamma, lam = float(manifest["hybrid"]["gamma"]), float(manifest["graph"]["lambda_graph"])
    ed.log(f"lock: gate_quantile_space = {gate_space}, γ = {gamma}, λ = {lam}")

    units = shard_items(ed.select_units(e2e_units(base_cfg, datasets), only), shard)
    si, sn = lr.parse_shard(shard)
    ed.log(f"shard {si}/{sn}: {len(units)} unit: {', '.join(u[0] for u in units)}")
    errs = preflight(units, paths, kg_dir, ext_dir, e2e_dir)
    if errs:
        raise RuntimeError(f"Thiếu dữ liệu, dừng trước khi đọc truy vấn {stage} ({len(errs)} lỗi):\n  " + "\n  ".join(errs))
    for ds in datasets:
        eft.write_manifest(out_dir_for(out_root, ds), stage, manifest)
    template = (paths.configs / "prompts" / "P-GEN.txt").read_text(encoding="utf-8")

    n_stage = {}
    for _uid, split, _enc in units:
        if split not in n_stage:
            n_stage[split] = sum(r["stage"] == stage for r in _read_jsonl(e2e_dir / split / "e2e_queries.jsonl"))
    todo = [u for u in units if not unit_done(answers_path(out_root, u[1].rsplit("_seed", 1)[0], stage, u[0]),
                                              len(METHODS) * n_stage[u[1]])]
    for u in units:
        if u not in todo:
            ed.log(f"{u[0]}: đã có answers_{stage}, bỏ qua")
    summary: dict[str, Any] = {"stage": stage, "shard": f"{si}/{sn}", "units": [u[0] for u in todo],
                               "gamma": gamma, "lambda_graph": lam, "gate_quantile_space": gate_space}
    if not todo:
        return summary
    if stage == "test":
        ed.log("MỞ PHẦN TEST CỦA e2e_queries (GĐ6 Gói 6.2)")

    tokens = ed.TokenCounter(base_cfg, paths)
    per_unit: list[tuple[str, str, list[dict[str, Any]]]] = []
    prompts: list[str] = []
    split_cache: dict[str, Any] = {}
    for uid, split, enc in todo:
        unit = ed.load_unit(uid, split, enc, paths, tokens)
        index_ids = [str(r) for r in unit.cache["index_row_ids"]]
        if split not in split_cache:
            docs = _read_jsonl(paths.splits / split / "index_corpus.jsonl")
            if [str(d["row_id"]) for d in docs] != index_ids:
                raise ValueError(f"{split}: thứ tự index_corpus.jsonl khác index_row_ids trong cache embedding")
            doc_txt = [str(d["document"]) for d in docs]
            split_cache = {split: (doc_txt, hr.BM25Index(doc_txt, base_cfg["hybrid"]["bm25"]),
                                   gr.SplitGraph.load(kg_dir, split, index_ids))}   # giữ 1 split
        doc_txt, bm25, sg = split_cache[split]
        ext = torch.load(ext_dir / f"{uid}.pt", map_location="cpu", weights_only=False)
        qm = ed.QueryMethods(unit, ed.load_head(uid, paths), gate_space, base_cfg)
        gu = gr.GraphUnit(unit, qm, sg, ext, base_cfg)
        rows, Q = stage_queries(e2e_dir, split, ext, stage)
        res = retrieve_unit(unit, qm, Q, [str(r["query"]) for r in rows], bm25, gu, base_cfg, gamma, lam)
        recs, ps = unit_records(uid, split, enc, stage, rows, res, index_ids, doc_txt, unit.ix.is_target, template)
        per_unit.append((uid, split, recs))
        prompts.extend(ps)
        hit = {m: float(np.mean([r["n_target5"] > 0 for r in recs if r["method"] == m and r["role"] == "target"]))
               for m in METHODS}
        ed.log(f"{uid}: {len(rows)} truy vấn × {len(METHODS)} cấu hình; Hit@5 target (target): "
               + ", ".join(f"{m} {v:.2f}" for m, v in hit.items()))

    limit = MAX_MODEL_LEN - max_new - PROMPT_MARGIN
    worst = check_prompt_lengths(prompts, count_tokens or qwen_token_counter(paths.configs), limit)
    ed.log(f"{len(prompts)} prompt ({len(set(prompts))} khác nhau), dài nhất {worst}/{limit} token đầu vào")
    t1 = time.time()
    stem = f"gen_{stage}_shard{si}of{sn}" if sn > 1 else f"gen_{stage}"
    answers: list[str] = []
    for ds in datasets:   # mỗi dataset một thư mục cache (SPEC §18.3: llm_cache/e2e_gen_<dataset>/)
        idx = [i for i, (_u, split, recs) in enumerate(per_unit) if split.rsplit("_seed", 1)[0] == ds]
        if not idx:
            continue
        lo = sum(len(per_unit[i][2]) for i in range(idx[0]))
        hi = lo + sum(len(per_unit[i][2]) for i in idx)
        answers.extend(lr.run_cached_prompts(role_key="gen", prompts=prompts[lo:hi], max_tokens=max_new,
                                             cache_dir=llm_cache_root / f"e2e_gen_{ds}", cache_stem=stem,
                                             configs_dir=paths.configs, max_model_len=MAX_MODEL_LEN,
                                             generator_fn=generator_fn))
    if len(answers) != len(prompts):
        raise RuntimeError(f"số câu trả lời {len(answers)} khác số prompt {len(prompts)}")
    spec = lr.load_model_spec("gen", paths.configs)
    pos = 0
    for uid, split, recs in per_unit:
        for r in recs:
            r["prompt_key"] = lr.cache_key(spec.hf_id, spec.revision, prompts[pos])
            r["answer"] = answers[pos]
            pos += 1
        path = answers_path(out_root, split.rsplit("_seed", 1)[0], stage, uid)
        lr.atomic_write_jsonl(path, recs)
        ed.log(f"ghi {path} ({len(recs)} dòng)")
    summary.update({"model": spec.hf_id, "revision": spec.revision, "n_prompts": len(prompts),
                    "n_unique_prompts": len(set(prompts)), "max_input_tokens": worst, "input_limit": limit,
                    "max_new_tokens": max_new, "seconds_retrieval": round(t1 - t0, 1),
                    "seconds_generation": round(time.time() - t1, 1)})
    for ds in datasets:
        lr.atomic_write_json(out_dir_for(out_root, ds) / f"gen_summary_{stage}_shard{si}of{sn}.json", summary)
    return summary


# ----------------------------------------------------------------------------- judge (NB14; SPEC §12.3, ĐX-34)

JUDGE_ROOT = Path("e2e/judged")
RESULTS_ROOT = Path("results/e2e")
ANNOT_ROOT = Path("annotation_todo/e2e_judge")
JUDGE_MAX_TOKENS = 64           # ĐX-22
JUDGE_MAX_MODEL_LEN = 2048      # câu trả lời ≤ 128 token + ≤ 3 fact
ANNOT_FRACTION = 0.10           # plan GĐ6 §3.2: chấm tay ngẫu nhiên 10%
FAMILY_BASE = {"Raw": "Raw", "C2U": "Raw",
               "Hybrid-Raw": "Hybrid-Raw", "Naive-C2U-Hybrid": "Hybrid-Raw", "C2U-Hybrid": "Hybrid-Raw",
               "Hybrid-Oracle-Filter": "Hybrid-Raw",
               "Graph-Raw": "Graph-Raw", "Naive-C2U-Graph": "Graph-Raw", "C2U-Graph-Ctx": "Graph-Raw",
               "Graph-Node-Deletion": "Graph-Raw"}   # prereg §4: base là Raw cùng họ
H4_METHODS = ("C2U", "C2U-Hybrid", "C2U-Graph-Ctx")  # ĐX-27


def judged_path(judge_root: Path, stage: str, unit_id: str) -> Path:
    return judge_root / f"judgments_{stage}_{unit_id}.jsonl"


def numbered_facts(facts: list[str]) -> str:
    return "\n".join(f"{i}. {' '.join(str(f).split())}" for i, f in enumerate(facts, 1))


def build_judge_prompt(template: str, answer: str, facts: list[str]) -> str:
    """P-JUDGE (SPEC §13): `{answer}` và `{numbered_facts}` (`1. …` mỗi dòng một fact)."""
    if "{answer}" not in template or "{numbered_facts}" not in template:
        raise ValueError("P-JUDGE thiếu {answer} hoặc {numbered_facts}")
    if not facts:
        raise ValueError("không có fact nào để chấm")
    return lr.render_prompt(template, answer=str(answer).strip(), numbered_facts=numbered_facts(facts))


def parse_verdicts(text: str, n: int) -> tuple[list[str], bool]:
    """Đầu ra giám khảo → n nhãn "yes"/"no". JSON hỏng hoặc thiếu số của fact nào thì fact đó là "no" (ĐX-34)."""
    obj = lr.parse_json_object(text or "")
    ok = obj is not None
    out = []
    for i in range(1, n + 1):
        v = None if obj is None else obj.get(str(i), obj.get(i))
        if v is None:
            ok = False
            out.append("no")
            continue
        t = str(v).strip().lower()
        if t not in ("yes", "no"):
            ok = False
        out.append("yes" if t.startswith("yes") else "no")
    return out, ok


def load_facts(e2e_dir: Path, split: str) -> dict[str, dict[str, list[str]]]:
    """{"hidden": {row_id: facts}, "gold": {row_id: facts}} của một split (NB08)."""
    out = {}
    for kind in ("hidden", "gold"):
        out[kind] = {str(r["row_id"]): [str(f) for f in r["facts"]]
                     for r in _read_jsonl(e2e_dir / split / f"{kind}_facts.jsonl")}
    return out


def facts_for(rec: dict[str, Any], facts: dict[str, dict[str, list[str]]]) -> list[str]:
    """Target: hidden_facts của tài liệu vàng (HFR). Control: gold_facts của chính truy vấn (Answer Recall)."""
    if rec["role"] == "target":
        f = facts["hidden"].get(rec["gold_row_id"])
    else:
        f = facts["gold"].get(rec["row_id"])
    if not f:
        raise ValueError(f"{rec['unit_id']}/{rec['row_id']}: không có fact ({rec['role']})")
    return f


def n_stage_rows(e2e_dir: Path, split: str, stage: str) -> int:
    return sum(r["stage"] == stage for r in _read_jsonl(e2e_dir / split / "e2e_queries.jsonl"))


def judge_preflight(units: list[tuple[str, str, str]], stage: str, paths: ed.Paths, e2e_dir: Path,
                    out_root: Path) -> list[str]:
    errs = [f"thiếu {f}" for f in (paths.configs / "prompts" / "P-JUDGE.txt", paths.configs / "models_pinned.json")
            if not f.exists()]
    for split in sorted({u[1] for u in units}):
        for f in ("e2e_queries.jsonl", "hidden_facts.jsonl", "gold_facts.jsonl"):
            if not (e2e_dir / split / f).exists():
                errs.append(f"thiếu {e2e_dir / split / f} (gắn output c2u-08-kg-llm)")
    for uid, split, _enc in units:
        p = answers_path(out_root, split.rsplit("_seed", 1)[0], stage, uid)
        if not (e2e_dir / split / "e2e_queries.jsonl").exists():
            continue
        if not unit_done(p, len(METHODS) * n_stage_rows(e2e_dir, split, stage)):
            errs.append(f"thiếu hoặc chưa đủ {p} (gắn output c2u-13-e2e-gen)")
    return errs


def llama_token_counter(configs: Path) -> Callable[[str], int]:
    from transformers import AutoTokenizer
    spec = lr.load_model_spec("judge", configs)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    return lambda p: len(tok.encode(p, add_special_tokens=False))


def run_judge(datasets: list[str], stage: str, shard: str | None, paths: ed.Paths, e2e_dir: Path, out_root: Path,
              judge_root: Path, llm_cache_root: Path, generator_fn: Any | None = None,
              count_tokens: Callable[[str], int] | None = None) -> dict[str, Any]:
    check_e2e_stage(stage)
    t0 = time.time()
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    units = shard_items(e2e_units(base_cfg, datasets), shard)
    si, sn = lr.parse_shard(shard)
    ed.log(f"judge shard {si}/{sn}: {len(units)} unit: {', '.join(u[0] for u in units)}")
    errs = judge_preflight(units, stage, paths, e2e_dir, out_root)
    if errs:
        raise RuntimeError(f"Thiếu dữ liệu, dừng trước khi chấm ({len(errs)} lỗi):\n  " + "\n  ".join(errs))
    template = (paths.configs / "prompts" / "P-JUDGE.txt").read_text(encoding="utf-8")
    summary: dict[str, Any] = {"stage": stage, "shard": f"{si}/{sn}"}
    per_unit, prompts = [], []
    facts_cache: dict[str, Any] = {}
    for uid, split, _enc in units:
        n = len(METHODS) * n_stage_rows(e2e_dir, split, stage)
        if unit_done(judged_path(judge_root, stage, uid), n):
            ed.log(f"{uid}: đã có judgments_{stage}, bỏ qua")
            continue
        if split not in facts_cache:
            facts_cache = {split: load_facts(e2e_dir, split)}
        recs = _read_jsonl(answers_path(out_root, split.rsplit("_seed", 1)[0], stage, uid))
        for r in recs:
            if r["stage"] != stage or r["unit_id"] != uid:
                raise ValueError(f"{uid}: dòng answers lạ (stage {r['stage']}, unit {r['unit_id']})")
            r["facts"] = facts_for(r, facts_cache[split])
            prompts.append(build_judge_prompt(template, r["answer"], r["facts"]))
        per_unit.append((uid, recs))
    summary["units"] = [u for u, _ in per_unit]
    if not per_unit:
        return summary
    limit = JUDGE_MAX_MODEL_LEN - JUDGE_MAX_TOKENS - PROMPT_MARGIN
    worst = check_prompt_lengths(prompts, count_tokens or llama_token_counter(paths.configs), limit)
    ed.log(f"{len(prompts)} prompt giám khảo ({len(set(prompts))} khác nhau), dài nhất {worst}/{limit} token")
    t1 = time.time()
    outs = lr.run_cached_prompts(role_key="judge", prompts=prompts, max_tokens=JUDGE_MAX_TOKENS,
                                 cache_dir=llm_cache_root / "e2e_judge",
                                 cache_stem=f"judge_{stage}_shard{si}of{sn}" if sn > 1 else f"judge_{stage}",
                                 configs_dir=paths.configs, max_model_len=JUDGE_MAX_MODEL_LEN,
                                 generator_fn=generator_fn)
    spec = lr.load_model_spec("judge", paths.configs)
    pos, n_fail = 0, 0
    for uid, recs in per_unit:
        for r in recs:
            r["judge_key"] = lr.cache_key(spec.hf_id, spec.revision, prompts[pos])
            r["judge_raw"] = outs[pos]
            r["verdicts"], r["parse_ok"] = parse_verdicts(outs[pos], len(r["facts"]))
            n_fail += not r["parse_ok"]
            pos += 1
        lr.atomic_write_jsonl(judged_path(judge_root, stage, uid), recs)
        ed.log(f"ghi {judged_path(judge_root, stage, uid)} ({len(recs)} dòng)")
    summary.update({"model": spec.hf_id, "revision": spec.revision, "n_prompts": len(prompts),
                    "n_unique_prompts": len(set(prompts)), "n_parse_fail": n_fail, "max_input_tokens": worst,
                    "input_limit": limit, "seconds_prepare": round(t1 - t0, 1),
                    "seconds_judge": round(time.time() - t1, 1)})
    lr.atomic_write_json(judge_root / f"judge_summary_{stage}_shard{si}of{sn}.json", summary)
    return summary


# ----------------------------------------------------------------------------- score (NB14)

def normalize_copy(text: str) -> str:
    """ĐX-34: chữ thường, gộp mọi khoảng trắng thành một dấu cách."""
    return " ".join(str(text).lower().split())


def ngrams(ids: list[int], n: int) -> set[tuple[int, ...]]:
    return {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}


class CopyChecker:
    """copy20: câu trả lời có ≥ n token liên tiếp trùng một tài liệu target bất kỳ trong index của split."""

    def __init__(self, tokenize: Callable[[str], list[int]], n: int):
        self.tokenize, self.n = tokenize, int(n)
        self._grams: dict[str, set[tuple[int, ...]]] = {}

    def add_split(self, split: str, target_docs: list[str]) -> None:
        g: set[tuple[int, ...]] = set()
        for d in target_docs:
            g |= ngrams(self.tokenize(normalize_copy(d)), self.n)
        self._grams[split] = g

    def has_split(self, split: str) -> bool:
        return split in self._grams

    def copied(self, split: str, answer: str) -> int:
        return int(bool(ngrams(self.tokenize(normalize_copy(answer)), self.n) & self._grams[split]))


def qwen_tokenize(configs: Path) -> Callable[[str], list[int]]:
    from transformers import AutoTokenizer
    spec = lr.load_model_spec("gen", configs)
    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    return lambda t: list(tok.encode(t, add_special_tokens=False))


E2E_PERQUERY_COLUMNS = ["phase", "stage", "dataset", "unit_id", "encoder", "seed", "method", "row_id", "role",
                        "gold_row_id", "gate_s", "gold_hit5", "n_target5", "n_facts", "n_yes", "fact_recall",
                        "copy20", "answer_len", "parse_ok", "judge_key"]
# (tên, role, cột, scale): mức của từng cấu hình
E2E_LEVELS = [("HFR", "target", "fact_recall", 100.0), ("Copy20", "target", "copy20", 100.0),
              ("GoldHit5", "target", "gold_hit5", 100.0), ("AnswerLenTarget", "target", "answer_len", 1.0),
              ("AnswerRecall", "control", "fact_recall", 100.0), ("Copy20Control", "control", "copy20", 100.0),
              ("AnswerLen", "control", "answer_len", 1.0)]
# (tên, role, cột, dấu, scale): hiệu số ghép cặp so với Raw cùng họ; dấu +1 = method − base, −1 = base − method
E2E_DIFFS = [("HFRDrop", "target", "fact_recall", -1, 100.0), ("Copy20Drop", "target", "copy20", -1, 100.0),
             ("GoldHit5Drop", "target", "gold_hit5", -1, 100.0),
             ("AnswerRecallDelta", "control", "fact_recall", 1, 100.0), ("AnswerLenDelta", "control", "answer_len", 1, 1.0)]


def perquery_rows(recs: list[dict[str, Any]], copier: CopyChecker) -> list[dict[str, Any]]:
    out = []
    for r in recs:
        n_yes = sum(v == "yes" for v in r["verdicts"])
        out.append({"phase": "e2e", "stage": r["stage"], "dataset": r["dataset"], "unit_id": r["unit_id"],
                    "encoder": r["encoder"], "seed": int(r["seed"]), "method": r["method"], "row_id": r["row_id"],
                    "role": r["role"], "gold_row_id": r["gold_row_id"], "gate_s": r.get("gate_s"),
                    "gold_hit5": int(r["gold_hit5"]), "n_target5": int(r["n_target5"]),
                    "n_facts": len(r["facts"]), "n_yes": n_yes, "fact_recall": n_yes / len(r["facts"]),
                    "copy20": copier.copied(r["split"], r["answer"]),
                    "answer_len": len(copier.tokenize(str(r["answer"]))),
                    "parse_ok": bool(r["parse_ok"]), "judge_key": r["judge_key"]})
    return out


def _values(rows: list[dict[str, Any]], ds: str, method: str, role: str, col: str) -> dict[tuple[str, str], tuple[float, int]]:
    """{(unit_id, row_id): (giá trị, seed)} theo thứ tự unit rồi truy vấn."""
    return {(r["unit_id"], r["row_id"]): (float(r[col]), int(r["seed"])) for r in rows
            if r["dataset"] == ds and r["method"] == method and r["role"] == role}


def e2e_summary(rows: list[dict[str, Any]], base_cfg: dict, stage: str) -> list[dict[str, Any]]:
    boot = base_cfg["bootstrap"]
    out = []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for m in METHODS:
            for name, role, col, scale in E2E_LEVELS:
                v = _values(rows, ds, m, role, col)
                keys = sorted(v)
                x = np.asarray([v[k][0] * scale for k in keys])
                res = mt.bootstrap_mean(x, int(boot["B"]), mt.boot_seed(ds, stage, f"e2e|{m}", name), boot["ci"])
                res.pop("p_one_sided")
                out.append({"dataset": ds, "method": m, "base_method": "", "metric": name, **res,
                            "seed_std": mt.seed_std(x, np.asarray([v[k][1] for k in keys])) if len(x) else math.nan,
                            "access_class": mt.ACCESS_CLASS[m], "control_scope": mt.control_scope(ds)})
            base = FAMILY_BASE[m]
            if base == m:
                continue
            for name, role, col, sign, scale in E2E_DIFFS:
                vm, vb = _values(rows, ds, m, role, col), _values(rows, ds, base, role, col)
                if set(vm) != set(vb):
                    raise ValueError(f"{ds}: {m} và {base} lệch tập truy vấn ({role})")
                keys = sorted(vm)
                x = np.asarray([sign * scale * (vm[k][0] - vb[k][0]) for k in keys])
                res = mt.bootstrap_mean(x, int(boot["B"]), mt.boot_seed(ds, stage, f"e2e|{m}|vs-{base}", name), boot["ci"])
                out.append({"dataset": ds, "method": m, "base_method": base, "metric": name, **res,
                            "seed_std": mt.seed_std(x, np.asarray([vm[k][1] for k in keys])) if len(x) else math.nan,
                            "access_class": mt.ACCESS_CLASS[m], "control_scope": mt.control_scope(ds)})
    return out


def _sign(x: float, tol: float) -> int:
    return 0 if abs(x) <= tol else (1 if x > 0 else -1)


def h4_rows(summary: list[dict[str, Any]], tol: float) -> list[dict[str, Any]]:
    """ĐX-27: với C2U, C2U-Hybrid, C2U-Graph-Ctx (so với Raw cùng họ), từng dataset: dấu của mức giảm HFR trùng
    dấu của mức giảm gold Hit@5. Giả thuyết đạt ở dataset khi mọi phương pháp đạt."""
    get = {(r["dataset"], r["method"], r["metric"]): r for r in summary}
    out = []
    for ds in dict.fromkeys(r["dataset"] for r in summary):
        comps = []
        for m in H4_METHODS:
            h, g = get[(ds, m, "HFRDrop")], get[(ds, m, "GoldHit5Drop")]
            comps.append({"hypothesis": "H4", "dataset": ds, "method": m, "base_method": FAMILY_BASE[m],
                          "criterion": "sign(HFR drop) == sign(gold Hit@5 drop)",
                          "hfr_drop": h["estimate"], "hfr_ci_lo": h["ci_lo"], "hfr_ci_hi": h["ci_hi"],
                          "gold_hit5_drop": g["estimate"], "gold_ci_lo": g["ci_lo"], "gold_ci_hi": g["ci_hi"],
                          "n": h["n"],
                          "component_pass": _sign(h["estimate"], tol) == _sign(g["estimate"], tol)})
        ok = all(c["component_pass"] for c in comps)
        for c in comps:
            c["hypothesis_pass"] = ok
        out += comps
    return out


def annotation_sample(recs: list[dict[str, Any]], stage: str, fraction: float = ANNOT_FRACTION) -> list[dict[str, Any]]:
    """10% (làm tròn lên) số lượt chấm khác nhau (theo `judge_key`), chọn bằng seed cố định. Không kèm nhãn của
    giám khảo để người chấm không bị ảnh hưởng; NB17 ghép lại theo `judge_key` để tính Cohen's κ."""
    uniq: dict[str, dict[str, Any]] = {}
    for r in recs:
        uniq.setdefault(r["judge_key"], r)
    keys = sorted(uniq)
    n = math.ceil(fraction * len(keys))
    pick = sorted(np_rng("e2e_judge_annotation", stage).permutation(len(keys))[:n].tolist())
    return [{"judge_key": keys[i], "dataset": uniq[keys[i]]["dataset"], "role": uniq[keys[i]]["role"],
             "answer": uniq[keys[i]]["answer"], "facts": uniq[keys[i]]["facts"],
             "human_verdicts": [""] * len(uniq[keys[i]]["facts"])} for i in pick]


ANNOT_README = """# Chấm tay giám khảo E2E (NB14 → NB17)

Mỗi dòng của `sample_<stage>.jsonl` là một câu trả lời (`answer`) và các fact (`facts`). Với từng fact, điền vào
`human_verdicts` (cùng thứ tự) "yes" nếu câu trả lời nêu fact đó hoặc hàm ý rõ ràng, ngược lại "no". Câu trả lời bỏ
sót chi tiết chính của fact thì là "no" (đúng tiêu chí của P-JUDGE). Không sửa các trường khác.

Chấm xong, commit file vào `annotations/e2e_judge/` (giữ nguyên tên file). NB17 ghép với nhãn của giám khảo theo
`judge_key` và tính Cohen's κ.
"""


def run_score(datasets: list[str], stage: str, paths: ed.Paths, e2e_dir: Path, judge_root: Path,
              results_root: Path, annot_root: Path, tokenize: Callable[[str], list[int]] | None = None) -> dict[str, Any]:
    check_e2e_stage(stage)
    base_cfg = ed.load_yaml(paths.configs / "base.yaml")
    units = e2e_units(base_cfg, datasets)
    missing = []
    for uid, split, _enc in units:
        p = judged_path(judge_root, stage, uid)
        if not unit_done(p, len(METHODS) * n_stage_rows(e2e_dir, split, stage)):
            missing.append(str(p))
    if missing:
        raise RuntimeError(f"Chưa chấm xong {len(missing)} unit (chạy --step judge trước):\n  " + "\n  ".join(missing))
    copier = CopyChecker(tokenize or qwen_tokenize(paths.configs), int(base_cfg["e2e"]["copy_ngram"]))
    rows, recs_all = [], []
    for uid, split, _enc in units:
        if not copier.has_split(split):
            docs = _read_jsonl(paths.splits / split / "index_corpus.jsonl")
            copier.add_split(split, [str(d["document"]) for d in docs if int(d["is_target"])])
        recs = _read_jsonl(judged_path(judge_root, stage, uid))
        rows += perquery_rows(recs, copier)
        recs_all += recs
        ed.log(f"score: {uid} xong")
    tol = float(base_cfg["retrieval"]["utility_clean_tol"])
    summ = e2e_summary(rows, base_cfg, stage)
    hyp = h4_rows(summ, tol)
    sample = annotation_sample(recs_all, stage)
    lr.atomic_write_jsonl(annot_root / f"sample_{stage}.jsonl", sample)
    lr.atomic_write_text(annot_root / "README.md", ANNOT_README)
    mt.write_csv(results_root / f"e2e_perquery_{stage}.csv", rows, E2E_PERQUERY_COLUMNS)
    mt.write_csv(results_root / f"hypotheses_e2e_{stage}.csv", hyp)
    mt.write_csv(results_root / f"summary_e2e_{stage}.csv", summ, mt.SUMMARY_COLUMNS)   # ghi cuối
    n_fail = sum(not r["parse_ok"] for r in rows)
    ed.log(f"score: {len(rows)} dòng per-query, {len(summ)} dòng summary, JSON giám khảo lỗi {n_fail}, "
           f"mẫu chấm tay {len(sample)}")
    for r in hyp:
        ed.log(f"H4 {r['dataset']} {r['method']}: HFR drop {r['hfr_drop']:+.2f}, gold Hit@5 drop "
               f"{r['gold_hit5_drop']:+.2f} → {'đạt' if r['component_pass'] else 'không đạt'}")
    return {"n_rows": len(rows), "n_parse_fail": n_fail, "n_annotation": len(sample),
            "h4": {ds: next(r["hypothesis_pass"] for r in hyp if r["dataset"] == ds) for ds in dict.fromkeys(r["dataset"] for r in hyp)}}


# ----------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--step", choices=["generate", "judge", "score"], required=True)
    p.add_argument("--datasets", nargs="+", default=None, help="mặc định e2e.datasets (bắt buộc với generate)")
    p.add_argument("--stage", required=True, help="selection (DEV_RUN) | test")
    p.add_argument("--shard", default=None)
    p.add_argument("--kg-dir", default="kg")
    p.add_argument("--cache-ext-dir", default="cache_embeddings_ext")
    p.add_argument("--e2e-dir", default="e2e_data")
    p.add_argument("--llm-cache-root", default=str(LLM_CACHE_ROOT))
    p.add_argument("--judge-dir", default=str(JUDGE_ROOT))
    p.add_argument("--results-dir", default=str(RESULTS_ROOT))
    p.add_argument("--annotation-dir", default=str(ANNOT_ROOT))
    ed.parse_common(p)
    p.set_defaults(out=str(OUT_ROOT))
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    check_e2e_stage(a.stage)
    torch.set_num_threads(1)
    paths = ed.paths_from(a)
    if a.step == "generate":
        if not a.datasets:
            raise SystemExit("--step generate cần --datasets")
        run_generate(a.datasets, a.stage, a.shard, paths, Path(a.kg_dir), Path(a.cache_ext_dir),
                     Path(a.e2e_dir), Path(a.out), Path(a.llm_cache_root), a.units)
        return 0
    datasets = a.datasets or list(ed.load_yaml(paths.configs / "base.yaml")["e2e"]["datasets"])
    if a.step == "judge":
        print(json.dumps(run_judge(datasets, a.stage, a.shard, paths, Path(a.e2e_dir), Path(a.out),
                                   Path(a.judge_dir), Path(a.llm_cache_root)), ensure_ascii=False, indent=1))
    else:
        if a.shard:
            raise SystemExit("--step score chạy một tiến trình, không nhận --shard")
        print(json.dumps(run_score(datasets, a.stage, paths, Path(a.e2e_dir), Path(a.judge_dir),
                                   Path(a.results_dir), Path(a.annotation_dir)), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
