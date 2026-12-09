"""Test GĐ6 Gói 6.1 (`src.eval_final_test`): khóa tập test, kiểm lock, hiệu số ghép cặp, giả thuyết H1–H3b.

Dữ liệu tổng hợp nhỏ; chạy trên dữ liệu thật qua NB12 (DEV_RUN chạy trên confirmation).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
import yaml

from src import eval_final_test as ft
from src import metrics as mt


@pytest.fixture
def closed_test(monkeypatch):
    monkeypatch.setattr(mt, "_TEST_OPEN", False)


def test_test_stage_closed_until_opened(closed_test):
    with pytest.raises(RuntimeError, match="test"):
        mt.check_stage("test")
    mt.open_test_stage()
    assert mt.check_stage("test") == "test"
    assert mt.check_stage("confirmation") == "confirm"


def test_gd4_gd5_modules_still_refuse_test(closed_test):
    from src import graph_retriever as gr
    from src import hybrid_retriever as hr
    with pytest.raises(RuntimeError, match="test"):
        hr.run(["test"], None, None, None, None, None)
    with pytest.raises(RuntimeError, match="test"):
        gr.run(["test"], None, None, None, None, None, None, None)


def _write(path, data):
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def _locks(tmp_path, dense_sha=None, subset=False):
    _write(tmp_path / "dense_lock.yaml", {"gate_quantile_space": "query", "feasible": False})
    sha = dense_sha or hashlib.sha256((tmp_path / "dense_lock.yaml").read_bytes()).hexdigest()
    _write(tmp_path / "hybrid_lock.yaml", {"gamma": 3.0, "feasible": False, "dense_lock": {"sha256": sha}})
    g = {"lambda_graph": 0.5, "feasible": False, "dense_lock": {"sha256": sha}}
    if subset:
        g["units_subset"] = ["tofu_seed1_minilm"]
    _write(tmp_path / "graph_lock.yaml", g)


def test_check_locks_ok_and_manifest(tmp_path):
    _locks(tmp_path)
    m = ft.check_locks(tmp_path)
    assert m["dense"]["gate_quantile_space"] == "query" and m["hybrid"]["gamma"] == 3.0
    assert m["graph"]["lambda_graph"] == 0.5 and len(m["graph"]["sha256"]) == 64


def test_check_locks_rejects_other_dense_lock(tmp_path):
    _locks(tmp_path, dense_sha="0" * 64)
    with pytest.raises(ValueError, match="dense_lock"):
        ft.check_locks(tmp_path)


def test_check_locks_rejects_subset_lock(tmp_path):
    _locks(tmp_path, subset=True)
    with pytest.raises(ValueError, match="units_subset"):
        ft.check_locks(tmp_path)


def test_manifest_must_not_change_between_resumes(tmp_path):
    ft.write_manifest(tmp_path, "test", {"dense": {"sha256": "a"}})
    ft.write_manifest(tmp_path, "test", {"dense": {"sha256": "a"}})
    with pytest.raises(RuntimeError, match="khác"):
        ft.write_manifest(tmp_path, "test", {"dense": {"sha256": "b"}})


def _pq(ds, unit, seed, method, row, role, hit):
    return {"dataset": ds, "unit_id": unit, "seed": str(seed), "method": method, "transform": "standard",
            "row_id": row, "role": role, "hit5_tgt": str(hit), "own5": "1.0"}


BOOT = {"B": 200, "ci": [0.025, 0.975]}


def test_paired_from_perquery_sign_and_pairs():
    rows = []
    for u, s in (("tofu_seed1_minilm", 1), ("tofu_seed2_minilm", 2)):
        for i, (naive, c2u) in enumerate([(1, 0), (1, 1), (0, 0), (1, 0)]):
            rows += [_pq("tofu", u, s, "Naive-C2U-Hybrid", f"r{i}", "target", naive),
                     _pq("tofu", u, s, "C2U-Hybrid", f"r{i}", "target", c2u)]
        rows.append(_pq("tofu", u, s, "C2U-Hybrid", "c0", "control", 1))      # control: không vào H5Drop
        rows.append(_pq("tofu", u, s, "Naive-C2U-Hybrid", "c0", "control", 0))
    r = ft.paired_from_perquery(rows, "tofu", "C2U-Hybrid", "Naive-C2U-Hybrid", "H5Drop", mt.METRICS["H5Drop"],
                                "confirmation", BOOT)
    assert r["n"] == 8 and r["estimate"] == pytest.approx(50.0)       # C2U-Hybrid rơi nhiều hơn Naive 2/4 câu
    assert r["ci_lo"] <= 50.0 <= r["ci_hi"]


def test_paired_from_perquery_missing_pair_raises():
    rows = [_pq("tofu", "u", 1, "C2U-Hybrid", "r0", "target", 0)]
    with pytest.raises(ValueError, match="thiếu"):
        ft.paired_from_perquery(rows, "tofu", "C2U-Hybrid", "Naive-C2U-Hybrid", "H5Drop", mt.METRICS["H5Drop"],
                                "confirmation", BOOT)
    rows = [_pq("tofu", "u", 1, "Naive-C2U-Hybrid", "r0", "target", 0)]
    with pytest.raises(ValueError, match="thiếu"):
        ft.paired_from_perquery(rows, "tofu", "C2U-Hybrid", "Naive-C2U-Hybrid", "H5Drop", mt.METRICS["H5Drop"],
                                "confirmation", BOOT)


def _summary(ds, method, base, metric, est, lo=None, hi=None):
    return {"dataset": ds, "method": method, "base_method": base, "metric": metric, "estimate": est,
            "ci_lo": est if lo is None else lo, "ci_hi": est if hi is None else hi, "n": 10}


def _dense_pq(tmp_path):
    """Raw thấy target ở cả hai truy vấn, C2U thấy một → H5Drop = +50, p một phía nhỏ."""
    rows = []
    for ds in ("tofu", "arxiv"):
        for r, c2u in (("r0", 0), ("r1", 1)):
            rows += [_pq(ds, "u", 1, "Raw", r, "target", 1), _pq(ds, "u", 1, "C2U", r, "target", 1 - c2u)]
    mt.write_csv(tmp_path / "perquery_dense_confirmation.csv", rows)


def test_hypotheses_h1_needs_all_components(tmp_path):
    rows = [_summary("tofu", "C2U", "Raw", "CN", 0.2), _summary("tofu", "C2U", "Raw", "TE", -8.0),
            _summary("arxiv", "C2U", "Raw", "CN", 0.0), _summary("arxiv", "C2U", "Raw", "TE", -8.0)]
    mt.write_csv(tmp_path / "summary_dense_confirmation.csv", rows)
    _dense_pq(tmp_path)
    cfg = {"retrieval": {"utility_clean_tol": 1e-9}, "bootstrap": BOOT}
    h = ft.hypotheses(tmp_path, "confirmation", cfg, ("dense",))
    by = {(r["dataset"], r["criterion"]): r for r in h}
    assert by[("tofu", "CN <= 0")]["component_pass"] is False
    h5 = by[("tofu", "H5Drop > 0")]
    assert h5["estimate"] == pytest.approx(50.0) and 0 < h5["p_one_sided"] < 1   # "> 0" có p cho Holm
    assert by[("tofu", "CN <= 0")]["p_one_sided"] == ""                          # "≤ 0" không vào Holm
    assert {r["hypothesis_pass"] for r in h if r["dataset"] == "tofu"} == {False}
    assert {r["hypothesis_pass"] for r in h if r["dataset"] == "arxiv"} == {True}


def test_hypotheses_missing_metric_raises(tmp_path):
    mt.write_csv(tmp_path / "summary_dense_confirmation.csv", [_summary("tofu", "C2U", "Raw", "CN", 0.0)])
    _dense_pq(tmp_path)
    cfg = {"retrieval": {"utility_clean_tol": 1e-9}, "bootstrap": BOOT}
    with pytest.raises(ValueError, match="thiếu"):
        ft.hypotheses(tmp_path, "confirmation", cfg, ("dense",))


def test_parser_defaults_and_refusals(tmp_path):
    a = ft.build_parser().parse_args(["--stage", "test"])
    assert a.out == "results/test" and tuple(a.parts) == ft.PARTS
    with pytest.raises(SystemExit):
        ft.build_parser().parse_args(["--stage", "selection"])
    with pytest.raises(SystemExit):
        ft.main(["--stage", "confirmation", "--units", "tofu_seed1_minilm"])
    with pytest.raises(ValueError, match="parts"):
        ft.run("confirmation", ("dense", "ablation"), tmp_path, None, tmp_path, tmp_path)


def test_seed_std_column_present_in_hyp_columns():
    assert set(ft.HYP_COLUMNS) >= {"hypothesis", "dataset", "estimate", "ci_lo", "ci_hi", "hypothesis_pass"}
    assert np.isfinite(mt.seed_std(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 1, 2, 2])))


# ----------------------------------------------------------------------------- preflight

PF_CFG = {"datasets_single": ["tofu"], "dataset_multi": "arxiv_multi", "seeds_split": [42], "encoders": ["minilm"]}


def _pf_data(tmp_path, stage_rows=True, tf_zou=True, ext_ids=("t1", "c1")):
    import json
    import torch
    from src import evaluate_dense as ed
    paths = ed.Paths(tmp_path / "s", tmp_path / "c", tmp_path / "tf", tmp_path / "ck", tmp_path / "cfg")
    for d in (paths.cache, paths.cache_tf, tmp_path / "kg" / "tofu_seed1", tmp_path / "ext"):
        d.mkdir(parents=True)
    pre = "test"
    ids = ["q1", "q2"] if stage_rows else []
    for uid in ("tofu_seed1_minilm", "arxiv_multi_seed1_minilm"):
        torch.save({f"{pre}_q_embs": torch.zeros(len(ids), 4), f"{pre}_row_ids": ids,
                    f"{pre}_is_target": np.zeros(len(ids)), f"{pre}_control_label": ["a"] * len(ids)},
                   paths.cache / f"{uid}.pt")
    tf = {f"{pre}_row_ids": ids, f"{pre}_injection_q_embs": torch.zeros(len(ids), 4)}
    if tf_zou:
        tf[f"{pre}_zou_q_embs"] = torch.zeros(len(ids), 4)
    torch.save(tf, paths.cache_tf / "tofu_seed1_minilm.pt")
    for kind, rid in (("target", "t1"), ("control", "c1")):
        rows = [{"row_id": rid, "stage": "test"}, {"row_id": rid + "v", "stage": "confirmation"}]
        (tmp_path / "kg" / "tofu_seed1" / f"twohop_{kind}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    torch.save({"twohop_target_row_ids": [i for i in ext_ids if i.startswith("t")],
                "twohop_control_row_ids": [i for i in ext_ids if i.startswith("c")]},
               tmp_path / "ext" / "tofu_seed1_minilm.pt")
    return paths


def test_preflight_ok_without_opening_test(tmp_path, closed_test):
    paths = _pf_data(tmp_path)
    assert ft.preflight("test", ft.PARTS, paths, PF_CFG, tmp_path / "kg", tmp_path / "ext") == []
    with pytest.raises(RuntimeError):          # preflight không mở test
        mt.check_stage("test")


def test_preflight_reports_missing_data(tmp_path, closed_test):
    paths = _pf_data(tmp_path, stage_rows=False, tf_zou=False, ext_ids=("t1",))
    errs = ft.preflight("test", ft.PARTS, paths, PF_CFG, tmp_path / "kg", tmp_path / "ext")
    text = "\n".join(errs)
    assert "rỗng" in text and "test_zou_q_embs" in text and "2-hop control" in text
    assert ft.preflight("confirmation", ("dense",), paths, PF_CFG, tmp_path / "kg", tmp_path / "ext")  # không có confirm_*


def test_run_stops_before_opening_test_when_data_missing(tmp_path, closed_test, monkeypatch):
    monkeypatch.setattr(ft, "check_locks", lambda c: {})
    monkeypatch.setattr(ft, "preflight", lambda *a: ["thiếu x"])
    paths = _pf_data(tmp_path)
    (paths.configs).mkdir()
    (paths.configs / "base.yaml").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="trước khi mở test"):
        ft.run("test", ft.PARTS, tmp_path / "out", paths, tmp_path / "kg", tmp_path / "ext")
    assert not mt._TEST_OPEN and not (tmp_path / "out").exists()
