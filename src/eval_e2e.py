"""Rò rỉ ở đầu ra LLM: sinh câu trả lời RAG cho 10 cấu hình E2E (GĐ6 Gói 6.2; SPEC §12.1–§12.3, §13, §14, §18).

Lệnh (notebook NB13, mỗi tài khoản một dataset):
    python -m src.eval_e2e --step generate --datasets tofu --stage test          # chính thức, sau tag prereg-test
    python -m src.eval_e2e --step generate --datasets tofu --stage selection     # DEV_RUN: không chạm phần test
Bước `judge` và `score` (NB14) chưa có.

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
"""
from __future__ import annotations

import argparse
import json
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
from src.acr_dataset import parse_split_name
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


# ----------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--step", choices=["generate", "judge", "score"], required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--stage", required=True, help="selection (DEV_RUN) | test")
    p.add_argument("--shard", default=None)
    p.add_argument("--kg-dir", default="kg")
    p.add_argument("--cache-ext-dir", default="cache_embeddings_ext")
    p.add_argument("--e2e-dir", default="e2e_data")
    p.add_argument("--llm-cache-root", default=str(LLM_CACHE_ROOT))
    ed.parse_common(p)
    p.set_defaults(out=str(OUT_ROOT))
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    check_e2e_stage(a.stage)
    if a.step != "generate":
        raise NotImplementedError(f"--step {a.step} thuộc NB14, chưa viết")
    torch.set_num_threads(1)
    run_generate(a.datasets, a.stage, a.shard, ed.paths_from(a), Path(a.kg_dir), Path(a.cache_ext_dir),
                 Path(a.e2e_dir), Path(a.out), Path(a.llm_cache_root), a.units)
    return 0


if __name__ == "__main__":
    sys.exit(main())
