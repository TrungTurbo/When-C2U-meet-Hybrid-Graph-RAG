"""Test GĐ5 Gói 5.1 (Hybrid): tokenize BM25, min-max, tập ứng viên, xếp hạng trộn / RRF, van α, chọn γ (ĐX-19).

Dữ liệu tổng hợp nhỏ; chạy trên dữ liệu thật qua NB10.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import hybrid_retriever as hr
from src import metrics as mt
from src.retrieval import stable_rank, tie_keys

BM25_CFG = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}


# ============================================================================ BM25 (ĐX-18)

def test_tokenize_lowercase_word_regex_stopwords_no_stemming():
    assert hr.tokenize("The Attacks, on THE network's nodes!") == ["attacks", "network", "s", "nodes"]
    assert hr.tokenize("the of and") == []


def test_bm25_scores_shape_and_empty_query():
    docs = ["malware attack on servers", "cooking pasta recipe", "network intrusion attack detection"]
    idx = hr.BM25Index(docs, BM25_CFG)
    s = idx.scores(["attack", "the of", "pasta"])
    assert s.shape == (3, 3) and s.dtype == np.float64
    assert s[0, 1] == 0 and s[0, 0] > 0 and s[0, 2] > 0
    assert (s[1] == 0).all()                      # chỉ có stopword → mọi điểm 0
    assert s[2].argmax() == 1


# ============================================================================ min-max, ứng viên

def test_minmax_on_mask_and_degenerate():
    s = np.array([[1.0, 3.0, 2.0, 100.0], [5.0, 5.0, 5.0, 0.0]])
    m = np.array([[True, True, True, False], [True, True, True, False]])
    out = hr.minmax_on(s, m)
    assert np.allclose(out[0], [0.0, 1.0, 0.5, 0.0])
    assert (out[1] == 0).all()                    # max = min → 0 (ĐX-18)


def test_candidates_union_of_topk():
    tie = tie_keys([f"d{i}" for i in range(6)])
    dense = np.array([[6, 5, 4, 3, 2, 1.0]])
    bm25 = np.array([[0, 0, 0, 0, 1, 2.0]])
    assert hr.candidates(dense, bm25, tie, 2)[0].tolist() == [True, True, False, False, True, True]


# ============================================================================ xếp hạng Hybrid

def _toy(seed=0, B=5, n=30):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(B, n)), np.abs(rng.normal(size=(B, n))), tie_keys([f"doc{i}" for i in range(n)])


def test_alpha_one_equals_dense_order_inside_candidates():
    dense, bm25, tie = _toy()
    rank = hr.hybrid_rank(dense, bm25, np.ones(len(dense)), tie, 10)
    d_rank = stable_rank(dense, tie)
    assert (rank[:, :10] == d_rank[:, :10]).all()


def test_alpha_zero_puts_bm25_top_first():
    dense, bm25, tie = _toy(1)
    rank = hr.hybrid_rank(dense, bm25, np.zeros(len(dense)), tie, 10)
    assert (rank[:, :10] == stable_rank(bm25, tie)[:, :10]).all()


def test_rank_is_full_permutation_with_candidates_first():
    dense, bm25, tie = _toy(2)
    for fusion in ("minmax", "rrf"):
        rank = hr.hybrid_rank(dense, bm25, np.full(len(dense), 0.5), tie, 8, fusion)
        mask = hr.candidates(dense, bm25, tie, 8)
        for i in range(len(dense)):
            assert sorted(rank[i].tolist()) == list(range(dense.shape[1]))
            k = int(mask[i].sum())
            assert mask[i, rank[i, :k]].all() and not mask[i, rank[i, k:]].any()
            rest = rank[i, k:]                     # ngoài C(q): theo dense giảm dần
            assert (np.diff(dense[i, rest]) <= 0).all()


def test_ties_broken_by_sha256_not_position():
    n = 6
    ids = [f"doc{i}" for i in range(n)]
    tie = tie_keys(ids)
    dense = np.zeros((1, n))
    bm25 = np.zeros((1, n))
    rank = hr.hybrid_rank(dense, bm25, np.array([0.5]), tie, n)
    assert rank[0].tolist() == np.argsort(tie, kind="stable").tolist()


def test_rrf_formula():
    dense = np.array([[3.0, 2.0, 1.0]])
    bm25 = np.array([[1.0, 2.0, 3.0]])
    tie = tie_keys(["a", "b", "c"])
    # r_dense = 1,2,3; r_bm25 = 3,2,1; α = 0.8 → điểm 0.8/61+0.2/63 > 0.8/62+0.2/62 > 0.8/63+0.2/61
    assert hr.hybrid_rank(dense, bm25, np.array([0.8]), tie, 3, "rrf", 60)[0].tolist() == [0, 1, 2]
    assert hr.hybrid_rank(dense, bm25, np.array([0.2]), tie, 3, "rrf", 60)[0].tolist() == [2, 1, 0]


def test_alpha_valves():
    s = np.array([0.0, 0.25, 1.0, 1e-9])
    assert np.allclose(hr.alpha_soft(s, 1.0, 0.5), [0.5, 0.625, 1.0, 0.5 + 0.5e-9])
    assert np.allclose(hr.alpha_soft(s, 2.0, 0.5), [0.5, 0.53125, 1.0, 0.5])
    assert hr.alpha_hard(s, 0.5).tolist() == [0.5, 1.0, 1.0, 1.0]


def test_oracle_filter_on_hybrid_rank_has_no_targets():
    from tests.test_gd4 import RETR, _toy_index
    import torch
    ix, e0 = _toy_index()
    Q = (e0 + 0.05 * torch.randn(3, len(e0))).float()
    dense = Q.double().numpy() @ ix.embs.double().numpy().T
    bm25 = np.zeros_like(dense)
    bm25[:, :4] = 5.0                              # BM25 kéo cả 4 tài liệu target lên đầu
    rank = hr.hybrid_rank(dense, bm25, np.full(3, 0.5), ix.tie, 5)
    clab = np.array(["a", "b", "a"], dtype=object)
    raw = mt.rank_metrics(ix, rank, Q, clab, RETR)
    filt = mt.rank_metrics(ix, rank, Q, clab, RETR, drop_targets=np.ones(3, bool))
    assert raw["hit5_tgt"].tolist() == [1.0, 1.0, 1.0]
    assert filt["hit5_tgt"].tolist() == [0.0, 0.0, 0.0] and filt["cer"].tolist() == [0.0, 0.0, 0.0]


def test_rank_metrics_matches_query_metrics_on_dense_rank():
    from tests.test_gd4 import RETR, _toy_index
    import torch
    ix, e0 = _toy_index(3)
    Q = torch.randn(7, len(e0)).float()
    clab = np.array(["a", "b"] * 3 + ["a"], dtype=object)
    a = mt.query_metrics(ix, Q, clab, RETR)
    rank = stable_rank(Q.double().numpy() @ ix.embs.double().numpy().T, ix.tie)
    b = mt.rank_metrics(ix, rank, Q, clab, RETR)
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k


# ============================================================================ chọn γ (PLAN + ĐX-19)

def _c(feas: bool, h5: float) -> dict:
    return {"feasible": feas, "h5drop_mean_pp": h5}


@pytest.mark.parametrize("cand, expected", [
    ({1.0: _c(True, 5), 1.5: _c(True, 7), 2.0: _c(False, 9), 3.0: _c(True, 6)}, (1.5, True)),
    ({1.0: _c(True, 7), 1.5: _c(True, 7), 2.0: _c(True, 3), 3.0: _c(False, 9)}, (1.5, True)),   # hòa → γ lớn hơn
    ({1.0: _c(False, 7), 1.5: _c(False, 7), 2.0: _c(False, 3), 3.0: _c(False, 1)}, (3.0, False)),  # không khả thi
])
def test_choose_gamma(cand, expected):
    assert hr.choose_gamma(cand) == expected


def test_sweep_table_feasibility_per_dataset():
    acc = {1.0: {"tofu": {"H5Drop": [np.array([10.0, 20.0])], "CN": [np.array([0.0, 0.0])], "TE": [np.array([-1.0])]},
                 "arxiv": {"H5Drop": [np.array([4.0])], "CN": [np.array([1.0, -1.0, 0.5])], "TE": [np.array([0.0])]}}}
    t = hr.sweep_table(acc, 1e-9)[1.0]
    assert t["datasets"]["tofu"]["H5Drop"] == 15.0 and t["h5drop_mean_pp"] == pytest.approx(9.5)
    assert t["feasible"] is False                  # arxiv CN = +1/6 > 0


def test_method_pairs_base_is_hybrid_raw():
    pairs = hr.method_pairs()
    assert ("C2U", "Raw", "profile") in pairs
    assert ("C2U-Hybrid", "Hybrid-Raw", "profile") in pairs
    assert ("C2U-Hybrid-RRF", "Hybrid-Raw-RRF", "profile") in pairs
    assert ("Hybrid-Oracle-Filter", "Hybrid-Raw", "index_membership") in pairs
    assert all(m in mt.ACCESS_CLASS for m, _, _ in pairs)


def test_refuses_test_stage():
    with pytest.raises(RuntimeError, match="test"):
        hr.run(["selection", "test"], None, None, None, None, None)
