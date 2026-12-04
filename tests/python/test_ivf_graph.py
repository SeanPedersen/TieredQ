"""Tests for IVFGraphIndex, including the TieredQ final refinement stage."""
import platform

import numpy as np
import pytest

from tieredq import IVFGraphIndex


def clustered_split(n_rows: int, n_queries: int, dims: int, seed: int, normalize: bool = False):
    rng = np.random.default_rng(seed)
    total = n_rows + n_queries
    centres = rng.normal(scale=4.0, size=(32, dims)).astype(np.float32)
    labels = rng.integers(0, len(centres), size=total)
    scale = 1.0 / np.sqrt(1.0 + np.arange(dims, dtype=np.float32) / 16.0)
    all_rows = (centres[labels] + rng.normal(size=(total, dims)).astype(np.float32)) * scale
    if normalize:
        norms = np.linalg.norm(all_rows, axis=1, keepdims=True)
        all_rows = all_rows / np.maximum(norms, 1e-12)
    all_rows = np.ascontiguousarray(all_rows, dtype=np.float32)
    return all_rows[:n_rows], all_rows[n_rows:]


def brute_force_top_k(rows: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    dists = np.sum((queries[:, None, :] - rows[None, :, :]) ** 2, axis=2)
    return np.argsort(dists, axis=1)[:, :k]


def recall_at_k(ids: np.ndarray, truth: np.ndarray) -> float:
    hits = sum(len(set(a).intersection(b)) for a, b in zip(ids, truth))
    return hits / truth.size


@pytest.mark.parametrize("final_metric,normalize", [("l2", False), ("cosine", True), ("ip", True)])
def test_ivf_graph_tieredq_recall_and_properties(final_metric, normalize):
    dims, n_rows, n_queries, k = 192, 2500, 40, 10
    rows, queries = clustered_split(n_rows, n_queries, dims, seed=10, normalize=normalize)
    truth = brute_force_top_k(rows, queries, k)

    index = IVFGraphIndex.build(
        rows,
        final="tieredq",
        final_code_bits=3 * dims,
        final_metric=final_metric,
        seed=42,
    )
    assert len(index) == n_rows
    assert index.dimensions == dims
    assert index.final == "tieredq"
    assert index.final_code_bits == 3 * dims
    assert index.final_metric == final_metric

    scores, ids = index.search(queries, k=k, effort=4.0)
    assert scores.shape == ids.shape == (n_queries, k)
    assert np.all(scores[:, :-1] >= scores[:, 1:])
    assert recall_at_k(ids, truth) >= 0.85

    # Per-row code storage scales directly with final_code_bits (zero block padding).
    compact = IVFGraphIndex.build(
        rows,
        final="tieredq",
        final_code_bits=dims,
        final_metric=final_metric,
        seed=42,
    )
    assert compact.storage_bytes < index.storage_bytes
    expected_code_delta = n_rows * ((3 * dims - dims) // 8)
    assert index.storage_bytes - compact.storage_bytes >= expected_code_delta


def test_ivf_graph_tieredq_high_dim_and_serialization():
    dims, n_rows, n_queries, k = 320, 2000, 32, 10
    rows, queries = clustered_split(n_rows, n_queries, dims, seed=20, normalize=True)
    truth = brute_force_top_k(rows, queries, k)

    index = IVFGraphIndex.build(rows, final="tieredq", final_metric="cosine", seed=7)
    assert index.final_code_bits == 2 * dims  # default when omitted
    scores, ids = index.search(queries, k=k, effort=4.0)
    assert recall_at_k(ids, truth) >= 0.80

    blob = index.serialize()
    loaded = IVFGraphIndex.deserialize(blob)
    assert loaded.final == "tieredq"
    assert loaded.final_code_bits == 2 * dims
    assert loaded.final_metric == "cosine"
    assert loaded.storage_bytes == index.storage_bytes
    assert loaded.serialize() == blob

    loaded_scores, loaded_ids = loaded.search(queries, k=k, effort=4.0)
    np.testing.assert_array_equal(loaded_ids, ids)
    np.testing.assert_array_equal(loaded_scores, scores)


def test_ivf_graph_tieredq_validation():
    rows, _ = clustered_split(64, 1, 64, seed=30)
    with pytest.raises(ValueError):
        IVFGraphIndex.build(rows, final="unknown")
    with pytest.raises(ValueError):
        IVFGraphIndex.build(rows, final="tieredq", final_metric="bad")
    with pytest.raises(ValueError):
        IVFGraphIndex.build(rows, final="tieredq", final_code_bits=64 * 8 + 1)


def test_neon_kernel_selection():
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        pytest.skip("NEON is available on AArch64")
    rows, queries = clustered_split(1000, 8, 128, seed=82)
    index = IVFGraphIndex.build(rows)
    scalar_scores, scalar_ids = index.search(queries, k=10, effort=2.0, kernel="scalar")
    neon_scores, neon_ids = index.search(queries, k=10, effort=2.0, kernel="neon")
    np.testing.assert_array_equal(neon_ids, scalar_ids)
    np.testing.assert_allclose(neon_scores, scalar_scores, rtol=1e-4, atol=1e-4)
