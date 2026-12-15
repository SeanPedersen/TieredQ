"""Python tests for unified multi-manifold TieredQ mode in TieredQIndex and TieredQIVFIndex."""
import numpy as np
import pytest

from tieredq import TieredQIndex, TieredQIVFIndex


def make_manifolds(n, d, manifolds, seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=3.0, size=(manifolds, d)).astype(np.float32)
    rows = np.empty((n, d), dtype=np.float32)
    span = max(4, d // manifolds)
    for i in range(n):
        m = i % manifolds
        noise = rng.normal(scale=0.05, size=d).astype(np.float32)
        start = (m * span) % d
        noise[start : start + span] = rng.normal(scale=1.5, size=min(span, d - start)).astype(np.float32)
        rows[i] = centers[m] + noise
    return rows


@pytest.mark.parametrize("metric", ["ip", "cosine", "l2"])
def test_flat_and_ivf_multi_manifold_roundtrip(metric, tmp_path):
    d, n, nq, k = 32, 1024, 16, 10
    data = make_manifolds(n, d, 4, seed=11)
    queries = make_manifolds(nq, d, 4, seed=13)

    # Flat TieredQIndex with manifolds=4
    flat = TieredQIndex(dimensions=d, code_bits=d * 2, metric=metric, fine_tiers=False, manifolds=4)
    flat.add(data)
    assert len(flat) == n
    assert 2 <= flat.manifolds <= 4
    f_scores, f_ids = flat.search(queries, k=k)
    assert f_scores.shape == (nq, k) and f_ids.shape == (nq, k)
    flat_path = tmp_path / f"flat_mm_{metric}.tq"
    flat.save(str(flat_path))
    loaded_flat = TieredQIndex.load(str(flat_path))
    assert loaded_flat.manifolds == flat.manifolds
    lf_scores, lf_ids = loaded_flat.search(queries, k=k)
    np.testing.assert_array_equal(lf_ids, f_ids)
    np.testing.assert_array_equal(lf_scores, f_scores)

    # TieredQIVFIndex with lists=0 and lists=32
    for lists in (0, 32):
        ivf = TieredQIVFIndex(dimensions=d, code_bits=d * 2, lists=lists, metric=metric,
                              fine_tiers=False, seed=5, manifolds=4)
        ivf.build(data)
        assert len(ivf) == n
        assert 2 <= ivf.manifolds <= 4
        np_val = min(ivf.lists, 16)
        scores, ids = ivf.search(queries, k=k, nprobe=np_val)
        assert scores.shape == (nq, k) and ids.shape == (nq, k)
        ivf_path = tmp_path / f"ivf_mm_{metric}_{lists}.tq"
        ivf.save(str(ivf_path))
        loaded_ivf = TieredQIVFIndex.load(str(ivf_path))
        assert loaded_ivf.manifolds == ivf.manifolds
        ls, li = loaded_ivf.search(queries, k=k, nprobe=np_val)
        np.testing.assert_array_equal(li, ids)
        np.testing.assert_array_equal(ls, scores)
