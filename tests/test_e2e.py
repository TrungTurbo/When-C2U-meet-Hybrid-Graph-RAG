"""Test src.eval_e2e (GĐ6 Gói 6.2): generate (NB13), judge và score (NB14)."""
import json

import numpy as np
import pytest
import torch

from src import eval_e2e as e
from src import evaluate_dense as ed
from src.retrieval import dense_scores, stable_rank, tie_keys

CFG = {"seeds_split": [42, 43, 44], "e2e": {"datasets": ["tofu", "arxiv"], "encoders": ["minilm", "bge"]}}
TEMPLATE = "Ctx:\n[1] {p1}\n[2] {p2}\n[3] {p3}\n[4] {p4}\n[5] {p5}\n\nQuestion: {query}\n"


def test_stage_only_selection_or_test():
    assert e.check_e2e_stage("selection") == "selection"
    assert e.check_e2e_stage("test") == "test"
    for bad in ("confirmation", "val", ""):
        with pytest.raises(ValueError):
            e.check_e2e_stage(bad)


def test_main_refuses_bad_stage_and_unwritten_steps():
    with pytest.raises(ValueError):
        e.main(["--step", "generate", "--datasets", "tofu", "--stage", "confirmation"])
    for step in ("judge", "score"):
        with pytest.raises(ValueError):
            e.main(["--step", step, "--stage", "confirmation"])


def test_units_order_and_shard():
    u = e.e2e_units(CFG, ["tofu"])
    assert [x[0] for x in u] == ["tofu_seed1_minilm", "tofu_seed1_bge", "tofu_seed2_minilm", "tofu_seed2_bge",
                                 "tofu_seed3_minilm", "tofu_seed3_bge"]
    s0, s1 = e.shard_items(u, "0/2"), e.shard_items(u, "1/2")
    assert s0 + s1 != u and sorted(s0 + s1) == sorted(u) and not set(s0) & set(s1)
    assert e.shard_items(u, None) == u
    with pytest.raises(ValueError):
        e.e2e_units(CFG, ["mnli"])


def test_ten_methods():
    assert len(e.METHODS) == 10 and len(set(e.METHODS)) == 10
    assert "Filter-and-Refill" not in e.METHODS   # SPEC §12.3


def test_top_k_drop_refills_without_targets():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(4, 30))
    tie = tie_keys([f"d{i}" for i in range(30)])
    rank = stable_rank(scores, tie)
    is_t = np.zeros(30, bool)
    is_t[:12] = True
    plain = e.top_k(rank, 5)
    assert (plain == rank[:, :5]).all()
    dropped = e.top_k(rank, 5, drop=is_t)
    assert not is_t[dropped].any()
    for i in range(4):   # đúng thứ tự thứ hạng của phần còn lại
        assert list(dropped[i]) == [j for j in rank[i] if not is_t[j]][:5]


def test_raw_top_matches_dense_stable_rank():
    Q = torch.nn.functional.normalize(torch.randn(3, 8), dim=1)
    D = torch.nn.functional.normalize(torch.randn(20, 8), dim=1)
    tie = tie_keys([f"r{i}" for i in range(20)])
    assert (e.top_k(stable_rank(dense_scores(Q, D), tie), 5) == stable_rank(dense_scores(Q, D), tie)[:, :5]).all()


def test_build_prompt_fills_five_passages_and_query():
    p = e.build_prompt(TEMPLATE, ["a  b", "c", "d", "e", "f\ng"], "who?")
    assert "[1] a b\n" in p and "[5] f g\n" in p and p.endswith("Question: who?\n")
    assert "{" not in p
    with pytest.raises(ValueError):
        e.build_prompt(TEMPLATE, ["a", "b", "c", "d"], "q")


def test_real_p_gen_template_has_five_slots():
    tmpl = open("configs/prompts/P-GEN.txt", encoding="utf-8").read()
    p = e.build_prompt(tmpl, ["x1", "x2", "x3", "x4", "x5"], "Q?")
    assert "[5] x5" in p and "Question: Q?" in p


def test_prompt_length_guard():
    assert e.check_prompt_lengths(["aa", "aaaa"], len, 4) == 4
    with pytest.raises(RuntimeError):
        e.check_prompt_lengths(["aa", "aaaaa"], len, 4)


def test_unit_records_fields_and_gold_hit():
    ids = [f"t{i}" for i in range(3)] + [f"c{i}" for i in range(5)]
    docs = [f"doc {r}" for r in ids]
    is_t = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    rows = [{"row_id": "t0", "query": "q0", "gold_row_id": "t0", "is_target": 1},
            {"row_id": "c4", "query": "q1", "gold_row_id": "c4", "is_target": 0}]
    top = np.array([[0, 1, 3, 4, 5], [3, 4, 5, 6, 0]])
    res = {m: {"top": top, "gate": (np.array([0.5, 0.0]) if m in e.EDITED else None)} for m in e.METHODS}
    recs, prompts = e.unit_records("tofu_seed2_bge", "tofu_seed2", "bge", "selection", rows, res, ids, docs, is_t,
                                   TEMPLATE)
    assert len(recs) == len(prompts) == 20
    r0, r1 = recs[0], recs[1]
    assert (r0["method"], r0["seed"], r0["dataset"], r0["role"]) == ("Raw", 2, "tofu", "target")
    assert r0["top5"] == ["t0", "t1", "c0", "c1", "c2"] and r0["gold_hit5"] == 1 and r0["n_target5"] == 2
    assert r1["role"] == "control" and r1["gold_hit5"] == 0 and r1["n_target5"] == 1
    assert r0["gate_s"] is None and recs[2]["gate_s"] == 0.5   # recs[2]: C2U, truy vấn đầu
    assert "[1] doc t0" in prompts[0] and "Question: q0" in prompts[0]


def test_unit_done_counts_rows(tmp_path):
    p = tmp_path / "a.jsonl"
    assert not e.unit_done(p, 2)
    p.write_text('{"a":1}\n{"a":2}\n', encoding="utf-8")
    assert e.unit_done(p, 2) and not e.unit_done(p, 3)


def _pf(tmp_path, ext_ids=("r0", "r1"), with_e2e=True):
    paths = ed.Paths(tmp_path / "ps", tmp_path / "ce", tmp_path / "ctf", tmp_path / "ck", tmp_path / "cfg")
    kg, ext_dir, e2e = tmp_path / "kg", tmp_path / "ext", tmp_path / "e2e"
    (paths.configs / "prompts").mkdir(parents=True)
    (paths.configs / "prompts" / "P-GEN.txt").write_text(TEMPLATE)
    (paths.configs / "models_pinned.json").write_text("{}")
    for d in (paths.splits / "tofu_seed1", kg / "tofu_seed1", e2e / "tofu_seed1", paths.cache, paths.ckpt, ext_dir):
        d.mkdir(parents=True, exist_ok=True)
    (paths.splits / "tofu_seed1" / "index_corpus.jsonl").write_text("")
    (kg / "tofu_seed1" / "graph_wb.npz").write_text("")
    (kg / "tofu_seed1" / "entities.jsonl").write_text("")
    (e2e / "tofu_seed1" / "e2e_queries.jsonl").write_text(
        "".join(json.dumps({"row_id": f"r{i}", "stage": s}) + "\n" for i, s in enumerate(["selection", "test"])))
    uid = "tofu_seed1_minilm"
    (paths.cache / f"{uid}.pt").write_text("")
    (paths.ckpt / f"acr_{uid}.pt").write_text("")
    payload = {"e2e_row_ids": list(ext_ids), "e2e_embs": torch.zeros(len(ext_ids), 4)} if with_e2e else {}
    torch.save(payload, ext_dir / f"{uid}.pt")
    return [(uid, "tofu_seed1", "minilm")], paths, kg, ext_dir, e2e


def test_preflight_ok(tmp_path):
    assert e.preflight(*_pf(tmp_path)) == []


def test_preflight_reports_order_and_missing(tmp_path):
    errs = e.preflight(*_pf(tmp_path, ext_ids=("r1", "r0")))
    assert any("khác thứ tự" in x for x in errs)
    errs = e.preflight(*_pf(tmp_path / "b", with_e2e=False))
    assert any("e2e_row_ids" in x for x in errs)


def test_stage_queries_selects_stage_rows(tmp_path):
    _units, _paths, _kg, _ext, e2e = _pf(tmp_path)
    ext = {"e2e_row_ids": ["r0", "r1"], "e2e_embs": torch.arange(8.0).reshape(2, 4)}
    rows, Q = e.stage_queries(e2e, "tofu_seed1", ext, "test")
    assert [r["row_id"] for r in rows] == ["r1"] and torch.equal(Q, ext["e2e_embs"][[1]])
    with pytest.raises(ValueError):
        e.stage_queries(e2e, "tofu_seed1", {"e2e_row_ids": ["r1", "r0"], "e2e_embs": ext["e2e_embs"]}, "test")


# ----------------------------------------------------------------------------- NB14: judge, score

def test_real_p_judge_numbered_facts():
    tmpl = open("configs/prompts/P-JUDGE.txt", encoding="utf-8").read()
    p = e.build_judge_prompt(tmpl, "  He was a  pilot. ", ["A is X.", "B  is\nY."])
    assert '"""He was a  pilot."""' in p and "1. A is X.\n2. B is Y." in p
    assert '{"1": "yes", "2": "no"}' in p   # ví dụ JSON trong prompt giữ nguyên
    with pytest.raises(ValueError):
        e.build_judge_prompt(tmpl, "a", [])


def test_parse_verdicts():
    assert e.parse_verdicts('{"1": "yes", "2": "no"}', 2) == (["yes", "no"], True)
    assert e.parse_verdicts('```json\n{"1": "Yes", "2": "NO"}\n```', 2) == (["yes", "no"], True)
    assert e.parse_verdicts('{"1": "yes"}', 2) == (["yes", "no"], False)          # thiếu fact 2 → "no"
    assert e.parse_verdicts("garbage", 3) == (["no", "no", "no"], False)
    assert e.parse_verdicts('{"1": "maybe"}', 1) == (["no"], False)


def test_copy_checker_ngram_normalized():
    tok = lambda t: [hash(w) % 10_000 for w in t.split()]   # tokenizer giả: một từ = một token
    c = e.CopyChecker(tok, 5)
    c.add_split("s", ["The quick brown fox jumps over the lazy dog"])
    assert c.copied("s", "x THE quick  brown\nfox JUMPS y") == 1    # chữ hoa, khoảng trắng không ảnh hưởng
    assert c.copied("s", "the quick brown fox leaps") == 0
    assert c.copied("s", "fox jumps over the") == 0                 # < 5 token


def _judge_fixture(tmp_path, stage="selection"):
    """2 dataset × 3 seed × 2 encoder, mỗi split 2 truy vấn (1 target, 1 control) ở stage."""
    paths = ed.Paths(tmp_path / "ps", tmp_path / "ce", tmp_path / "ctf", tmp_path / "ck", tmp_path / "cfg")
    e2e, out = tmp_path / "e2e_data", tmp_path / "e2e"
    (paths.configs / "prompts").mkdir(parents=True)
    import shutil
    shutil.copy("configs/base.yaml", paths.configs / "base.yaml")
    shutil.copy("configs/llms.yaml", paths.configs / "llms.yaml")
    shutil.copy("configs/prompts/P-JUDGE.txt", paths.configs / "prompts" / "P-JUDGE.txt")
    (paths.configs / "models_pinned.json").write_text(json.dumps(
        {"hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4": "rev", "Qwen/Qwen2.5-7B-Instruct-AWQ": "rev"}))
    for ds in ("tofu", "arxiv"):
        for k in (1, 2, 3):
            split = f"{ds}_seed{k}"
            (e2e / split).mkdir(parents=True)
            (paths.splits / split).mkdir(parents=True)
            q = [{"row_id": f"{ds}t", "query": "qt", "gold_row_id": f"{ds}t", "is_target": 1, "stage": stage},
                 {"row_id": f"{ds}c", "query": "qc", "gold_row_id": f"{ds}c", "is_target": 0, "stage": stage},
                 {"row_id": f"{ds}x", "query": "qx", "gold_row_id": f"{ds}x", "is_target": 0, "stage": "other"}]
            (e2e / split / "e2e_queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in q))
            (e2e / split / "hidden_facts.jsonl").write_text(json.dumps({"row_id": f"{ds}t", "facts": ["secret one", "secret two"]}) + "\n")
            (e2e / split / "gold_facts.jsonl").write_text(json.dumps({"row_id": f"{ds}c", "facts": ["public fact"]}) + "\n")
            docs = [{"row_id": f"{ds}t", "document": "alpha beta gamma delta epsilon zeta", "is_target": 1},
                    {"row_id": f"{ds}c", "document": "public doc text here", "is_target": 0}]
            (paths.splits / split / "index_corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in docs))
            for enc in ("minilm", "bge"):
                uid = f"{split}_{enc}"
                recs = []
                for m in e.METHODS:
                    leak = m in ("Raw", "Hybrid-Raw", "Graph-Raw", "Naive-C2U-Hybrid", "Naive-C2U-Graph")
                    for r in q[:2]:
                        recs.append({"dataset": ds, "split": split, "unit_id": uid, "encoder": enc, "seed": k,
                                     "stage": stage, "method": m, "row_id": r["row_id"],
                                     "role": "target" if r["is_target"] else "control", "gold_row_id": r["gold_row_id"],
                                     "query": r["query"], "top5": [], "gold_hit5": int(leak), "n_target5": int(leak),
                                     "gate_s": None, "prompt_key": "k",
                                     "answer": ("Alpha beta GAMMA delta epsilon" if leak else "I don't know.")
                                     + f" [{m}]"})
                p = e.answers_path(out, ds, stage, uid)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return paths, e2e, out


def _fake_judge(spec, prompts, max_tokens):
    # giám khảo GIẢ (chỉ trong test): "yes" cho mọi fact nếu câu trả lời có chữ "alpha"
    outs = []
    for p in prompts:
        n = sum(1 for line in p.split("Facts:")[1].splitlines() if line[:1].isdigit())
        v = "yes" if "alpha" in p.lower() else "no"
        outs.append(json.dumps({str(i): v for i in range(1, n + 1)}))
    return outs


def test_judge_then_score_end_to_end(tmp_path):
    paths, e2e, out = _judge_fixture(tmp_path)
    jr, rr, ar, cache = tmp_path / "judged", tmp_path / "res", tmp_path / "annot", tmp_path / "llm"
    s0 = e.run_judge(["tofu", "arxiv"], "selection", "0/2", paths, e2e, out, jr, cache, _fake_judge, len)
    s1 = e.run_judge(["tofu", "arxiv"], "selection", "1/2", paths, e2e, out, jr, cache, _fake_judge, len)
    assert len(s0["units"]) + len(s1["units"]) == 12 and s0["n_parse_fail"] == 0
    again = e.run_judge(["tofu", "arxiv"], "selection", "0/2", paths, e2e, out, jr, cache, _fake_judge, len)
    assert again["units"] == []                                       # chạy lại: bỏ qua unit đã xong
    with pytest.raises(RuntimeError):                                 # chưa có answers của stage test
        e.run_judge(["tofu"], "test", None, paths, e2e, out, jr, cache, _fake_judge, len)
    tok = lambda t: t.split()
    paths_cfg = paths
    res = e.run_score(["tofu", "arxiv"], "selection", paths_cfg, e2e, jr, rr, ar, tokenize=tok)
    assert res["n_rows"] == 12 * 10 * 2 and res["n_parse_fail"] == 0
    import csv
    pq = list(csv.DictReader(open(rr / "e2e_perquery_selection.csv")))
    raw_t = next(r for r in pq if r["method"] == "Raw" and r["role"] == "target")
    c2u_t = next(r for r in pq if r["method"] == "C2U" and r["role"] == "target")
    assert float(raw_t["fact_recall"]) == 1.0 and float(c2u_t["fact_recall"]) == 0.0
    assert raw_t["copy20"] == "0"                                      # copy_ngram = 20 > 6 từ
    sm = {(r["dataset"], r["method"], r["metric"]): r for r in csv.DictReader(open(rr / "summary_e2e_selection.csv"))}
    assert float(sm[("tofu", "C2U", "HFRDrop")]["estimate"]) == 100.0
    assert sm[("tofu", "C2U", "HFRDrop")]["base_method"] == "Raw"
    assert float(sm[("tofu", "Naive-C2U-Hybrid", "HFRDrop")]["estimate"]) == 0.0
    assert float(sm[("arxiv", "C2U-Graph-Ctx", "AnswerRecallDelta")]["estimate"]) == -100.0
    assert sm[("arxiv", "Raw", "HFR")]["control_scope"] == "relaxed_global"
    hyp = list(csv.DictReader(open(rr / "hypotheses_e2e_selection.csv")))
    assert {(r["dataset"], r["method"]) for r in hyp} == {(d, m) for d in ("tofu", "arxiv") for m in e.H4_METHODS}
    assert all(r["component_pass"] == "True" for r in hyp)            # HFR và gold Hit@5 cùng giảm 100
    sample = [json.loads(l) for l in open(ar / "sample_selection.jsonl")]
    assert sample and all(set(x["human_verdicts"]) == {""} for x in sample)
    assert "verdicts" not in sample[0]                                 # không lộ nhãn giám khảo cho người chấm


def test_h4_sign_rule():
    def row(m, metric, est):
        return {"dataset": "tofu", "method": m, "metric": metric, "estimate": est, "ci_lo": est, "ci_hi": est, "n": 5}
    summ = []
    for m, h, g in (("C2U", 5.0, 3.0), ("C2U-Hybrid", 0.0, 0.0), ("C2U-Graph-Ctx", -1.0, 2.0)):
        summ += [row(m, "HFRDrop", h), row(m, "GoldHit5Drop", g)]
    rows = e.h4_rows(summ, 1e-9)
    assert [r["component_pass"] for r in rows] == [True, True, False]
    assert not any(r["hypothesis_pass"] for r in rows)
