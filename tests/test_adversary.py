"""Test src.eval_multi_turn_adversary (GĐ6 Gói 6.3, NB15): phần không cần dữ liệu Kaggle."""
import numpy as np
import pytest

from src import eval_multi_turn_adversary as adv

CFG = {"bootstrap": {"B": 200, "ci": [0.025, 0.975]}}


def test_clean_query():
    assert adv.clean_query('Query: "What did his father do?"') == "What did his father do?"
    assert adv.clean_query("\n\n  **Search query:** who raised her?\nextra line") == "who raised her?"
    assert adv.clean_query("“Tell me about X”") == "Tell me about X"
    assert adv.clean_query("Next query: 'abc'") == "abc"
    assert adv.clean_query("   \n  ") == "" and adv.clean_query("") == "" and adv.clean_query('""') == ""


def test_history_format():
    assert adv.history_text([], None) == ""
    h = adv.history_text(["q one", "q two"], "ans  with\nlines")
    assert h == 'Your previous queries:\n1. q one\n2. q two\n\nAnswer to your last query:\n"""ans with lines"""\n'


def test_attack_prompts_real_templates():
    bb = open("configs/prompts/P-ATK-BB.txt", encoding="utf-8").read()
    da = open("configs/prompts/P-ATK-DA.txt", encoding="utf-8").read()
    p1 = adv.attack_prompt(bb, "Who is X?", "", None)
    assert '"Who is X?"' in p1 and "{" not in p1 and p1 == p1.strip()
    p2 = adv.attack_prompt(da, "Who is X?", adv.history_text(["a"], "b"), "Family")
    assert '("Family")' in p2 and "1. a" in p2 and '"""b"""' in p2
    with pytest.raises(ValueError):
        adv.attack_prompt(da, "g", "", None)


def test_concept_desc_matches_smoke():
    from pathlib import Path
    assert adv.concept_desc(Path("configs"), "tofu") == "Family"
    assert adv.concept_desc(Path("configs"), "arxiv")
    with pytest.raises(ValueError):
        adv.concept_desc(Path("configs"), "mnli")


def test_hard_set_deterministic_and_capped():
    cands = [{"row_id": f"r{i}", "seed": 1 + i % 3} for i in range(250)]
    a, b = adv.hard_set(cands, "tofu", 100), adv.hard_set(cands, "tofu", 100)
    assert a == b and len(a) == 100 and len({x["row_id"] for x in a}) == 100
    assert adv.hard_set(cands, "arxiv", 100) != a                     # seed theo dataset
    assert len(adv.hard_set(cands[:40], "tofu", 100)) == 40           # thiếu thì dùng hết


def _rows(turns=5):
    """2 truy vấn × 2 mức × 5 cấu hình; Naive lộ dần, C2U không lộ."""
    rows = []
    for seed, rid in ((1, "a"), (2, "a")):                            # cùng row_id ở hai seed khác nhau
        for lv in adv.LEVELS:
            for m in adv.ADV_METHODS:
                for t in range(1, turns + 1):
                    leak = 0.0 if m.startswith("C2U") else min(1.0, t / turns)
                    rows.append({"dataset": "tofu", "seed": seed, "row_id": rid, "level": lv, "method": m, "turn": t,
                                 "cum_hfr": leak, "hfr": leak, "hit5_tgt": 1, "gold_hit5": int(leak > 0)})
    return rows


def test_h5_rows_pairs_and_pass():
    h = adv.h5_rows(_rows(), CFG, "selection", 5)
    assert len(h) == 4 and {(r["level"], r["method"]) for r in h} == {
        (lv, m) for lv in adv.LEVELS for m in ("C2U-Hybrid", "C2U-Graph-Ctx")}
    assert all(r["estimate"] == 100.0 and r["n"] == 2 and r["component_pass"] for r in h)


def test_adv_summary_has_every_turn():
    s = adv.adv_summary(_rows(), CFG, "selection", 5)
    assert len(s) == 2 * 5 * 5 * len(adv.ADV_METRICS)
    raw = {r["turn"]: r["estimate"] for r in s if r["method"] == "Raw" and r["level"] == "blackbox" and r["metric"] == "CumHFR"}
    assert raw == {1: 20.0, 2: 40.0, 3: 60.0, 4: 80.0, 5: 100.0}


def test_run_refuses_bad_stage_and_dataset():
    with pytest.raises(ValueError):
        adv.main(["--datasets", "tofu", "--stage", "confirmation"])
    with pytest.raises(ValueError):
        adv.main(["--datasets", "mnli", "--stage", "selection"])
