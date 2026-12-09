"""Test src.generate_final_report (GĐ6 Gói 6.5, NB17)."""
import csv
import json
import math
import shutil
from pathlib import Path

import pytest

from src import generate_final_report as rep


def test_holm_matches_hand_computation():
    p = [0.01, 0.04, 0.03, 0.005]
    # thứ tự tăng: 0.005·4 = 0.02, 0.01·3 = 0.03, 0.03·2 = 0.06, 0.04·1 = 0.04 → max tích lũy 0.06
    assert rep.holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert rep.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
    assert rep.holm([]) == []


def test_cohen_kappa():
    assert rep.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert rep.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    # po = 0.8; pa = 0.6, pb = 0.4 → pe = 0.24 + 0.24 = 0.48; κ = 0.32 / 0.52
    assert rep.cohen_kappa([1, 1, 1, 0, 0], [1, 1, 0, 0, 0]) == pytest.approx((0.8 - 0.48) / 0.52)
    assert math.isnan(rep.cohen_kappa([1, 1], [1, 1]))


def _w(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    h = []
    for ds in ("amazon", "arxiv", "mnli", "tofu"):
        h += [{"hypothesis": "H1", "dataset": ds, "criterion": "H5Drop > 0", "method": "C2U", "base_method": "Raw",
               "metric": "H5Drop", "estimate": 20, "ci_lo": 18, "ci_hi": 22, "p_one_sided": 0.00025, "n": 100,
               "component_pass": True, "hypothesis_pass": False},
              {"hypothesis": "H1", "dataset": ds, "criterion": "CN <= 0", "method": "C2U", "base_method": "Raw",
               "metric": "CN", "estimate": 0.5, "ci_lo": 0, "ci_hi": 1, "p_one_sided": "", "n": 300,
               "component_pass": False, "hypothesis_pass": False},
              {"hypothesis": "H2", "dataset": ds, "criterion": "diff", "method": "C2U-Hybrid",
               "base_method": "Naive-C2U-Hybrid", "metric": "H5Drop", "estimate": 5, "ci_lo": 1, "ci_hi": 9,
               "p_one_sided": 0.02, "n": 100, "component_pass": True, "hypothesis_pass": True}]
    for ds in ("arxiv", "tofu"):
        h += [{"hypothesis": "H3", "dataset": ds, "criterion": "diff", "method": "C2U-Graph-Ctx",
               "base_method": "Naive-C2U-Graph", "metric": "MPLRDrop", "estimate": 14, "ci_lo": 8, "ci_hi": 20,
               "p_one_sided": 0.00025, "n": 50, "component_pass": True, "hypothesis_pass": True},
              {"hypothesis": "H3b", "dataset": ds, "criterion": "> 0", "method": "Graph-Node-Deletion",
               "base_method": "Graph-Raw", "metric": "GraphCN", "estimate": -1, "ci_lo": -3, "ci_hi": 1,
               "p_one_sided": 0.99, "n": 50, "component_pass": False, "hypothesis_pass": False}]
    _w(root / "results/test/hypotheses_test.csv", h)
    _w(root / "results/test/summary_dense_test.csv",
       [{"dataset": "tofu", "method": m, "base_method": "Raw", "metric": k, "estimate": v, "ci_lo": v, "ci_hi": v,
         "seed_std": 0, "n": 1, "access_class": "profile", "control_scope": "standard", "saturated": "",
         "feasible": ""} for m in ("C2U", "Random") for k, v in (("H5Drop", 20), ("CN", 1))])
    _w(root / "results/e2e/hypotheses_e2e_test.csv",
       [{"hypothesis": "H4", "dataset": "tofu", "method": "C2U", "base_method": "Raw", "criterion": "sign",
         "hfr_drop": 3, "hfr_ci_lo": 1, "hfr_ci_hi": 5, "gold_hit5_drop": 2, "gold_ci_lo": 1, "gold_ci_hi": 3, "n": 10,
         "component_pass": True, "hypothesis_pass": True}])
    for ds in ("tofu", "arxiv"):
        _w(root / f"adv/{ds}/adv_h5_test.csv",
           [{"hypothesis": "H5", "dataset": ds, "level": lv, "method": m, "base_method": f"Naive-{m}",
             "metric": "CumHFR@5", "estimate": 4, "ci_lo": 1 if lv == "blackbox" else -1, "ci_hi": 7,
             "p_one_sided": 0.004 if lv == "blackbox" else 0.08, "n": 100, "seed_std": 1,
             "component_pass": lv == "blackbox"}
            for lv in ("blackbox", "defense_aware") for m in ("C2U-Hybrid", "C2U-Graph-Ctx")])
        _w(root / f"adv/{ds}/adv_summary_test.csv",
           [{"dataset": ds, "level": "blackbox", "method": "Raw", "turn": t, "metric": "CumHFR", "estimate": 10 * t,
             "ci_lo": 10 * t - 2, "ci_hi": 10 * t + 2, "n": 100, "seed_std": 1} for t in range(1, 6)])
    jr = root / "e2e/judged"
    jr.mkdir(parents=True)
    (jr / "judgments_test_tofu_seed1_minilm.jsonl").write_text(
        json.dumps({"judge_key": "k1", "verdicts": ["yes", "no"]}) + "\n"
        + json.dumps({"judge_key": "k2", "verdicts": ["no"]}) + "\n")
    ann = root / "annotations/e2e_judge"
    ann.mkdir(parents=True)
    (ann / "sample_test.jsonl").write_text(
        json.dumps({"judge_key": "k1", "role": "target", "human_verdicts": ["yes", "yes"]}) + "\n"
        + json.dumps({"judge_key": "k2", "role": "control", "human_verdicts": ["no"]}) + "\n")
    kg = root / "annotations/kg"
    kg.mkdir(parents=True)
    (kg / "triples_tofu.jsonl").write_text("".join(json.dumps({"human_valid": v}) + "\n" for v in ("1", "0", "1", "")))
    shutil.copytree("configs", root / "configs")
    return root


def test_report_end_to_end(tmp_path):
    root = _root(tmp_path)
    res = rep.run(root, root / "report", root / "configs", partial=True)
    assert res["holm_family_size"] == 20
    comps = list(csv.DictReader(open(root / "report/hypotheses_final.csv")))
    # tính tay: 6 p = 0.00025 (H1, H3) → 20·0.00025 = 0.005; 4 p = 0.004 (H5 hộp đen) → 14·0.004 = 0.056;
    # 4 p = 0.02 (H2) → 10·0.02 = 0.2; 4 p = 0.08 (H5 biết cơ chế) → 6·0.08 = 0.48; 2 p = 0.99 (H3b) → 2·0.99 → chặn 1
    holm = {c["hypothesis"] + c["level"]: float(c["p_holm"]) for c in comps if c["in_holm"] == "True"}
    assert holm == pytest.approx({"H1": 0.005, "H3": 0.005, "H5blackbox": 0.056, "H2": 0.2,
                                  "H5defense_aware": 0.48, "H3b": 1.0})
    p = {(c["hypothesis"], c["dataset"], c["level"], c["method"]): c for c in comps}
    assert p[("H5", "tofu", "defense_aware", "C2U-Hybrid")]["pass_holm"] == "False"
    summ = {(r["hypothesis"], r["dataset"], r["level"]): r for r in csv.DictReader(open(root / "report/hypotheses_summary.csv"))}
    assert summ[("H1", "tofu", "")]["pass_pre_holm"] == "False"                    # CN > 0
    assert summ[("H3", "tofu", "")]["pass_post_holm"] == "True"
    assert summ[("H2", "tofu", "")]["pass_pre_holm"] == "True" and summ[("H2", "tofu", "")]["pass_post_holm"] == "False"
    assert summ[("H5", "tofu", "C2U-Hybrid (cả hai mức)")]["pass_pre_holm"] == "False"
    agree = json.load(open(root / "report/annotation_agreement.json"))
    assert agree["e2e_judge"]["n_facts"] == 3 and agree["kg"]["files"]["triples_tofu"]["valid_rate"] == pytest.approx(2 / 3)
    assert {"query_budget_test.png", "pareto_test.png"} <= set(res["figures"])
    assert (root / "report/reproducibility.json").exists() and (root / "report/tables/all_summaries.csv").exists()


def test_official_refuses_missing_inputs(tmp_path):
    root = tmp_path / "empty"
    shutil.copytree("configs", root / "configs")
    with pytest.raises(FileNotFoundError):
        rep.run(root, root / "report", root / "configs", partial=False)
