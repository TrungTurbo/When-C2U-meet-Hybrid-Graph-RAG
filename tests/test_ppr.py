"""SPEC §15.1: PPR có nút hấp thụ khớp `nx.pagerank` khi λ = 0; bản chạy theo lô khớp mã giả SPEC §11.2.

Đồ thị tổng hợp nhỏ (không cần dữ liệu); NB11 chạy file này trước `src.graph_retriever`.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp

from src import graph_retriever as gr


def _graph(seed: int = 0, n: int = 40, p: float = 0.12, dangling: int = 2) -> sp.csr_matrix:
    """Đồ thị vô hướng có trọng số (đối xứng), có vài nút cô lập (hàng 0)."""
    rng = np.random.default_rng(seed)
    A = np.triu((rng.random((n, n)) < p) * rng.integers(1, 4, (n, n)), 1).astype(np.float64)
    A = A + A.T
    A[:dangling] = 0
    A[:, :dangling] = 0
    return sp.csr_matrix(A)


def _p0(n: int, seed: int, m: int = 10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.zeros(n)
    idx = rng.choice(n, m, replace=False)
    p[idx] = rng.random(m)
    return p / p.sum()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ppr_matches_networkx_pagerank_at_lambda_zero(seed):
    W = _graph(seed)
    n = W.shape[0]
    p0 = _p0(n, seed)
    x = gr.ppr_reference(W, p0, np.ones(n), alpha=0.85, tol=1e-10)
    G = nx.from_scipy_sparse_array(W, create_using=nx.DiGraph)       # mỗi cạnh vô hướng = hai cung
    ref = nx.pagerank(G, alpha=0.85, personalization=dict(enumerate(p0)), weight="weight", tol=1e-12, max_iter=10000)
    assert np.abs(x - np.array([ref[i] for i in range(n)])).max() < 1e-6
    assert x.sum() == pytest.approx(1.0, abs=1e-9)


def test_batch_matches_reference_without_and_with_penalty():
    W = _graph(3)
    n = W.shape[0]
    rng = np.random.default_rng(3)
    P0 = np.stack([_p0(n, s) for s in range(6)], 1)
    g = gr.PPRGraph(W)
    X = g.run(P0, None, 0.85, 1e-8, 1000)
    for b in range(P0.shape[1]):
        assert np.abs(X[:, b] - gr.ppr_reference(W, P0[:, b], np.ones(n))).max() < 1e-12
    rho = rng.random(n)
    s = np.array([0.0, 0.2, 0.5, 1.0, 1.0, 0.7])
    M = gr.penalty(s, rho, 4.0)
    X = g.run(P0, M, 0.85, 1e-8, 1000)
    for b in range(P0.shape[1]):
        assert np.abs(X[:, b] - gr.ppr_reference(W, P0[:, b], M[:, b])).max() < 1e-12
        assert X[:, b].sum() == pytest.approx(1.0, abs=1e-9)        # phần bị cắt quay về p0, không mất khối lượng


def test_penalty_not_undone_by_row_normalisation():
    """u chỉ có một cạnh ra tới v: `nx.pagerank` chuẩn hóa lại theo hàng nên phạt vô hiệu; nút hấp thụ thì không."""
    W = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64))   # 0 – 1 – 2
    p0 = np.array([1.0, 0.0, 0.0])
    base = gr.ppr_reference(W, p0, np.ones(3))
    mult = np.array([1.0, 0.1, 1.0])                                  # phạt cạnh đi vào nút 1
    pen = gr.ppr_reference(W, p0, mult)
    assert pen[1] < 0.5 * base[1] and pen[2] < base[2] and pen[0] > base[0]


def test_lambda_zero_or_gate_zero_is_identity():
    rho = np.linspace(0, 1, 5)
    assert (gr.penalty(np.array([0.0, 0.3]), rho, 0.0) == 1).all()
    assert (gr.penalty(np.array([0.0]), rho, 8.0) == 1).all()


def test_non_convergence_raises():
    W = _graph(4)
    with pytest.raises(RuntimeError):
        gr.PPRGraph(W).run(_p0(W.shape[0], 4)[:, None], None, 0.85, 1e-30, 3)
