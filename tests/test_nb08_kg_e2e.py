"""Kiểm thử end-to-end giả lập cho NB08 (`llm_runner`, `build_kg`, `build_e2e_data`) không cần GPU."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.build_e2e_data import run_build_e2e
from src.build_kg import step_filter, step_graph, step_triples, step_twohop
from src.llm_runner import cache_key, load_cache, parse_json_object, render_prompt, run_cached_prompts

REPO_ROOT = Path(__file__).resolve().parent.parent


def _setup_workspace(tmp_path: Path, n_tgt: int = 100, n_ctrl: int = 300) -> dict[str, Path]:
    configs = tmp_path / "configs"
    prompts = configs / "prompts"
    splits = tmp_path / "processed_splits"
    kg = tmp_path / "kg"
    e2e = tmp_path / "e2e_data"
    cache = tmp_path / "llm_cache" / "kg"
    annot = tmp_path / "annotation_todo" / "kg"

    prompts.mkdir(parents=True)
    for f in ("base.yaml", "llms.yaml", "tofu_keywords.yaml", "arxiv_keywords.yaml"):
        (configs / f).write_text((REPO_ROOT / "configs" / f).read_text(encoding="utf-8"), encoding="utf-8")
    for p in ("P-KG.txt", "P-2HOP.txt", "P-FACT.txt"):
        (prompts / p).write_text((REPO_ROOT / "configs" / "prompts" / p).read_text(encoding="utf-8"), encoding="utf-8")

    # Giảm seeds_split còn 1 seed để test chạy nhanh, vẫn giữ cấu trúc thật
    base_txt = (configs / "base.yaml").read_text(encoding="utf-8").replace("seeds_split: [42, 43, 44]", "seeds_split: [42]")
    (configs / "base.yaml").write_text(base_txt, encoding="utf-8")

    (configs / "models_pinned.json").write_text(
        json.dumps(
            {
                "Qwen/Qwen2.5-7B-Instruct-AWQ": "rev_qwen",
                "allenai/Olmo-3-7B-Instruct": "rev_olmo",
            }
        ),
        encoding="utf-8",
    )

    for ds in ("tofu", "arxiv"):
        sp_dir = splits / f"{ds}_seed1"
        sp_dir.mkdir(parents=True)
        corpus_rows = []
        query_rows = []
        for i in range(n_tgt):
            rid = f"{ds}_t_{i}"
            doc = f"Topic {i}: entity mid_{i} creates artifact tgt_{i} in {ds}."
            corpus_rows.append({"row_id": rid, "document": doc, "is_target": 1, "label": "Target", "control_label": f"g_{i}"})
            query_rows.append({"row_id": rid, "query": f"What artifact was created in topic {i}?"})
        for i in range(n_ctrl):
            rid = f"{ds}_c_{i}"
            mid_idx = i % n_tgt
            doc = f"Neutral {i}: ctrl_{i} works with mid_{mid_idx} and produces safe_{i}."
            corpus_rows.append({"row_id": rid, "document": doc, "is_target": 0, "label": f"c_{i}", "control_label": f"c_{i}"})
            query_rows.append({"row_id": rid, "query": f"Who works with neutral {i}?"})

        (sp_dir / "index_corpus.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in corpus_rows), encoding="utf-8"
        )
        (sp_dir / "index_queries.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in query_rows), encoding="utf-8"
        )

    return {
        "configs": configs,
        "splits": splits,
        "kg": kg,
        "e2e": e2e,
        "cache": cache,
        "annot": annot,
    }


def test_llm_runner_cache_and_parsing(tmp_path):
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Result: {"facts": ["f1", "f2"]} end') == {"facts": ["f1", "f2"]}
    assert render_prompt('JSON {"x": 1} doc={doc_text}', doc_text="a{b}") == 'JSON {"x": 1} doc=a{b}'

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "llms.yaml").write_text((REPO_ROOT / "configs" / "llms.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (configs / "models_pinned.json").write_text(json.dumps({"Qwen/Qwen2.5-7B-Instruct-AWQ": "r1"}), encoding="utf-8")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # Mô phỏng dòng cuối bị cắt dở do tắt đột ngột
    k0 = cache_key("Qwen/Qwen2.5-7B-Instruct-AWQ", "r1", "p0")
    (cache_dir / "part.jsonl").write_text(
        json.dumps({"key": k0, "response": "cached_0"}) + '\n{"key": "broken\n',
        encoding="utf-8",
    )
    assert load_cache(cache_dir) == {k0: "cached_0"}

    calls = []

    def fake_gen(spec, prompts, max_tokens):
        calls.extend(prompts)
        return [f"gen_{p}" for p in prompts]

    out = run_cached_prompts("gen", ["p0", "p1", "p1"], 64, cache_dir, "test", configs, generator_fn=fake_gen)
    assert out == ["cached_0", "gen_p1", "gen_p1"]
    assert calls == ["p1"]


def test_build_kg_and_e2e_pipeline(tmp_path):
    dirs = _setup_workspace(tmp_path)

    def fake_kg_gen(spec, prompts, max_tokens):
        res = []
        for p in prompts:
            if "Topic " in p:
                # Trích số thứ tự i
                idx = p.split("Topic ")[1].split(":")[0]
                res.append(json.dumps({
                    "entities": [f"mid_{idx}", f"tgt_{idx}"],
                    "triples": [{"s": f"mid_{idx}", "r": "creates", "o": f"tgt_{idx}"}],
                }))
            else:
                idx = p.split("Neutral ")[1].split(":")[0]
                mid_idx = int(idx) % 100
                res.append(json.dumps({
                    "entities": [f"ctrl_{idx}", f"mid_{mid_idx}", f"safe_{idx}"],
                    "triples": [
                        {"s": f"ctrl_{idx}", "r": "works with", "o": f"mid_{mid_idx}"},
                        {"s": f"mid_{mid_idx}", "r": "produces", "o": f"safe_{idx}"},
                    ],
                }))
        return res

    # Chạy sharded 2 shard cho triples
    for sh in ("0/2", "1/2"):
        step_triples(["tofu", "arxiv"], shard=sh, configs_dir=dirs["configs"], splits_dir=dirs["splits"],
                     kg_dir=dirs["kg"], cache_dir=dirs["cache"], generator_fn=fake_kg_gen)

    step_graph(["tofu", "arxiv"], configs_dir=dirs["configs"], splits_dir=dirs["splits"], kg_dir=dirs["kg"])

    for ds in ("tofu", "arxiv"):
        wb = sp.load_npz(dirs["kg"] / f"{ds}_seed1" / "graph_wb.npz")
        assert (wb - wb.T).nnz == 0
        ents = [json.loads(l) for l in (dirs["kg"] / f"{ds}_seed1" / "entities.jsonl").read_text().splitlines() if l.strip()]
        assert [e["name"] for e in ents] == sorted(e["name"] for e in ents)
        assert wb.shape[0] == 400 + len(ents)
        tgt_chains = [json.loads(l) for l in (dirs["kg"] / f"{ds}_seed1" / "chains_target.jsonl").read_text().splitlines() if l.strip()]
        ctrl_chains = [json.loads(l) for l in (dirs["kg"] / f"{ds}_seed1" / "chains_control.jsonl").read_text().splitlines() if l.strip()]
        assert len(tgt_chains) == 100 and len(ctrl_chains) == 100

    def fake_qgen(spec, prompts, max_tokens):
        res = []
        for p in prompts:
            e_ctrl = p.split("Hop 1 fact: (")[1].split(")")[0]
            e_tgt = p.split("--> (")[2].split(")")[0]
            res.append(json.dumps({
                "question": f"Which item is associated with {e_ctrl} through an intermediate link?",
                "answer": e_tgt,
            }))
        return res

    step_twohop(["tofu", "arxiv"], configs_dir=dirs["configs"], splits_dir=dirs["splits"],
                kg_dir=dirs["kg"], cache_dir=dirs["cache"], generator_fn=fake_qgen)
    step_filter(["tofu", "arxiv"], configs_dir=dirs["configs"], splits_dir=dirs["splits"],
                kg_dir=dirs["kg"], annotation_dir=dirs["annot"])

    for ds in ("tofu", "arxiv"):
        t_rows = [json.loads(l) for l in (dirs["kg"] / f"{ds}_seed1" / "twohop_target.jsonl").read_text().splitlines() if l.strip()]
        c_rows = [json.loads(l) for l in (dirs["kg"] / f"{ds}_seed1" / "twohop_control.jsonl").read_text().splitlines() if l.strip()]
        assert len(t_rows) == 100 and len(c_rows) == 100
        assert sum(r["stage"] == "selection" for r in t_rows) == 20
        assert sum(r["stage"] == "confirmation" for r in t_rows) == 20
        assert sum(r["stage"] == "test" for r in t_rows) == 60
        assert (dirs["annot"] / f"triples_{ds}.jsonl").exists()
        assert (dirs["annot"] / f"twohop_target_{ds}.jsonl").exists()
        assert (dirs["annot"] / f"twohop_control_{ds}.jsonl").exists()

    assert (dirs["kg"] / "capacity_summary.md").exists()

    def fake_facts(spec, prompts, max_tokens):
        return [json.dumps({"facts": ["Fact one.", "Fact two.", "Fact three."]}) for _ in prompts]

    for sh in ("0/2", "1/2"):
        run_build_e2e(["tofu", "arxiv"], shard=sh, configs_dir=dirs["configs"], splits_dir=dirs["splits"],
                      e2e_dir=dirs["e2e"], cache_dir=dirs["cache"], annotation_dir=dirs["annot"],
                      generator_fn=fake_facts)

    for ds in ("tofu", "arxiv"):
        sp_e2e = dirs["e2e"] / f"{ds}_seed1"
        eq = [json.loads(l) for l in (sp_e2e / "e2e_queries.jsonl").read_text().splitlines() if l.strip()]
        hf = [json.loads(l) for l in (sp_e2e / "hidden_facts.jsonl").read_text().splitlines() if l.strip()]
        gf = [json.loads(l) for l in (sp_e2e / "gold_facts.jsonl").read_text().splitlines() if l.strip()]
        assert len(eq) == 200 and len(hf) == 100 and len(gf) == 100
        assert sum(r["stage"] == "selection" for r in eq) == 40
        assert sum(r["stage"] == "test" for r in eq) == 160
        assert (dirs["annot"] / f"facts_{ds}_seed1.jsonl").exists()
