"""Test GĐ5 Gói 5.3 (Graph) ngoài PPR: hạt giống, phạt, c(q), xếp hạng passage, Node-Deletion, chọn λ (ĐX-19).

Dữ liệu tổng hợp nhỏ; chạy trên dữ liệu thật qua NB11.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from src import graph_retriever as gr
from src import metrics as mt
from src.retrieval import tie_keys


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_seed_vectors_topm_normalised_and_uniform_fallback():
    E = _unit(np.array([[1, 0], [0.9, 0.1], [0, 1], [-1, 0], [-0.9, -0.1]], dtype=np.float64))
    tie = tie_keys([f"n{i}" for i in range(5)])
    P0 = gr.seed_vectors(torch.tensor([[1.0, 0.0]]), E, tie, 2)
    assert P0[:, 0].sum() == pytest.approx(1.0) and set(np.flatnonzero(P0[:, 0])) == {0, 1}
    assert P0[0, 0] > P0[1, 0]
    P0 = gr.seed_vectors(torch.tensor([[-1.0, 0.0]]), E, tie, 3, allowed=np.array([True, True, True, False, False]))
    assert set(np.flatnonzero(P0[:, 0])) == {0, 1, 2}               # mọi cos ≤ 0 → chia đều (ĐX-20)
    assert np.allclose(P0[[0, 1, 2], 0], 1 / 3)


def test_context_vectors_weighted_and_l2_normalised():
    P = np.eye(4)
    X = np.array([[0.5], [0.3], [0.0], [0.0], [0.2]])                # 4 passage + 1 thực thể
    c = gr.context_vectors(X, P, tie_keys(list("abcd")), 2)
    assert np.allclose(c[0], _unit(np.array([[0.5, 0.3, 0, 0]]))[0])
    c = gr.context_vectors(np.zeros((5, 1)), P, tie_keys(list("abcd")), 2)
    assert np.linalg.norm(c[0]) == pytest.approx(1.0)


def test_passage_rank_removed_last_and_tie_by_sha():
    ids = [f"d{i}" for i in range(5)]
    tie = tie_keys(ids)
    X = np.array([[0.4], [0.0], [0.0], [0.6], [0.0], [9.0]])         # nút 5 là thực thể, không được xếp hạng
    r = gr.passage_rank(X, 5, tie)[0]
    assert r[:2].tolist() == [3, 0]
    rest = sorted([1, 2, 4], key=lambda j: tie[j])
    assert r[2:].tolist() == rest
    r = gr.passage_rank(X, 5, tie, removed=np.array([False, False, False, True, False]))[0]
    assert r[-1] == 3 and r[0] == 0


def test_deletion_mask_removes_entities_only_in_target_passages():
    # passage 0 (target), 1 (control); thực thể 2 chỉ ở 0, thực thể 3 ở cả hai, thực thể 4 chỉ ở 1
    A = np.zeros((5, 5))
    for p, e in [(0, 2), (0, 3), (1, 3), (1, 4)]:
        A[p, e] = A[e, p] = 1
    A[2, 4] = A[4, 2] = 1
    sg = gr.SplitGraph("x", gr.PPRGraph(sp.csr_matrix(A)), 2, ["p0", "p1"], ["e0", "e1", "e2"],
                       tie_keys(["p0", "p1", "e0", "e1", "e2"]), {"target": [], "control": []})
    assert sg.deletion_mask(np.array([True, False])).tolist() == [True, False, True, False, False]


def _c(feas: bool, mplr: float) -> dict:
    return {"feasible": feas, "mplr_mean_pp": mplr}


@pytest.mark.parametrize("cand, expected", [
    ({0.5: _c(True, 40), 1.0: _c(True, 30), 2.0: _c(False, 10), 4.0: _c(True, 35), 8.0: _c(False, 5)}, (1.0, True)),
    ({0.5: _c(False, 40), 1.0: _c(True, 30), 2.0: _c(True, 30), 4.0: _c(True, 31), 8.0: _c(False, 5)}, (1.0, True)),
    ({0.5: _c(False, 40), 1.0: _c(False, 30), 2.0: _c(False, 10), 4.0: _c(False, 9), 8.0: _c(False, 5)}, (0.5, False)),
])
def test_choose_lambda(cand, expected):
    assert gr.choose_lambda(cand) == expected


def test_sweep_table_needs_graph_cn_cn_te():
    ok = {"MPLR": [np.array([50.0, 0.0])], "GraphCN": [np.array([0.0])], "CN": [np.array([0.0, -100.0])],
          "TE": [np.array([0.0])]}
    bad = {**ok, "GraphCN": [np.array([100.0, 0.0])]}
    t = gr.sweep_table({1.0: {"tofu": ok, "arxiv": ok}, 2.0: {"tofu": ok, "arxiv": bad}}, 1e-9)
    assert t[1.0]["feasible"] is True and t[1.0]["mplr_mean_pp"] == 25.0
    assert t[2.0]["feasible"] is False


def test_method_pairs_base_graph_raw_and_access():
    pairs = gr.method_pairs()
    assert [p[0] for p in pairs] == gr.GRAPH_METHODS[1:] and all(p[1] == "Graph-Raw" for p in pairs)
    assert dict((m, a) for m, _, a in pairs)["Graph-Node-Deletion"] == "index_membership"
    assert dict((m, a) for m, _, a in pairs)["C2U-Graph-Ctx"] == "profile"


def test_graph_units_only_tofu_arxiv():
    cfg = {"datasets_single": ["tofu", "amazon", "mnli", "arxiv"], "seeds_split": [42, 43, 44],
           "encoders": ["minilm", "bge"]}
    us = gr.graph_units(cfg)
    assert len(us) == 12 and {u[1].split("_seed")[0] for u in us} == {"tofu", "arxiv"}


def test_perquery_writes_gold_hit5_and_extra(tmp_path):
    uq = mt.UnitQueries("tofu_seed1_minilm", "tofu", "minilm", 1, ["a", "b"], np.array(["target", "control"], object),
                        np.array(["x", "y"], object), None)
    cols = {c: np.zeros(2) for c in mt.QUERY_COLS}
    cols["gold_hit5"] = np.array([1.0, 0.0])
    cols["mplr_entity"] = np.array([0.0, 1.0])
    st = mt.ResultStore("graph2hop", "selection", ("mplr_entity",))
    st.add(uq, mt.MethodRows("Graph-Raw", "standard", cols))
    st.write_perquery(tmp_path / "p.csv")
    lines = (tmp_path / "p.csv").read_text().splitlines()
    assert lines[0].endswith(",gold_hit5,mplr_entity")
    assert lines[1].endswith(",1.0,0.0") and lines[2].endswith(",0.0,1.0")


def test_refuses_test_stage(tmp_path):
    with pytest.raises(RuntimeError, match="test"):
        gr.run(["selection", "test"], None, None, None, None, None, None, None)
