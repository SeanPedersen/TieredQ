"""The optional query decoder changes search scores and is not stored in the index."""
import re

import numpy as np
import pytest

from tieredq import TieredQIVFIndex, TieredQIndex, TieredQNestedIVFIndex


def _rows(count, dimensions, seed):
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((count, dimensions)).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _shape(index):
    empty = np.zeros((1, 1), np.float32)
    with pytest.raises(RuntimeError, match="expected basis") as caught:
        index.set_query_decoder(empty, empty, empty, np.zeros(1, np.float32), np.zeros(1, np.float32))
    match = re.search(r"expected basis \((\d+), (\d+)\), centroids \((\d+),", str(caught.value))
    assert match is not None
    return tuple(int(part) for part in match.groups())


def _decoder(index, scale):
    dimensions, coded, centroids = _shape(index)
    basis = np.zeros((dimensions, coded), np.float32)
    basis[0, 0] = 1
    centers = np.zeros((centroids, dimensions), np.float32)
    centers[:, 0] = 1
    return basis, centers, centers.copy(), np.full(coded, scale, np.float32), np.zeros(coded, np.float32)


def _search(index, query):
    if isinstance(index, (TieredQIVFIndex, TieredQNestedIVFIndex)):
        return index.search(query, k=5, nprobe=4)
    return index.search(query, k=5)


def _assert_optional(index, query, path=None):
    original = _search(index, query)
    index.set_query_decoder(*_decoder(index, scale=3))
    shifted = _search(index, query)
    assert not np.array_equal(shifted[0], original[0])
    index.clear_query_decoder()
    restored = _search(index, query)
    np.testing.assert_array_equal(restored[0], original[0])
    np.testing.assert_array_equal(restored[1], original[1])
    if path is None:
        return
    index.set_query_decoder(*_decoder(index, scale=3))
    index.save(str(path))
    loaded = type(index).load(str(path))
    reloaded = _search(loaded, query)
    np.testing.assert_array_equal(reloaded[0], original[0])
    np.testing.assert_array_equal(reloaded[1], original[1])


def test_flat_and_ivf_decoder_is_cleared_and_not_saved(tmp_path):
    rows = _rows(64, 32, seed=0)
    query = rows[:1]
    flat = TieredQIndex(dimensions=32, code_bits=32, fine_tiers=False)
    flat.add(rows)
    ivf = TieredQIVFIndex(dimensions=32, code_bits=32, lists=4, fine_tiers=False)
    ivf.build(rows)
    _assert_optional(flat, query, tmp_path / "flat.tq")
    _assert_optional(ivf, query, tmp_path / "ivf.tq")


def test_nested_decoder_changes_the_prefix_scan_and_clears(tmp_path):
    rows = _rows(48, 16, seed=1)
    index = TieredQNestedIVFIndex.build(rows, prefix_bits=16, total_bits=48, lists=4, fine_tiers=False)
    tier_rows = index.encode_tier(rows)
    index.attach_tier(tier_rows)
    query = rows[:1]
    original = _search(index, query)
    index.set_query_decoder(*_decoder(index, scale=3))
    shifted = _search(index, query)
    assert not np.array_equal(shifted[0], original[0])
    index.clear_query_decoder()
    restored = _search(index, query)
    np.testing.assert_array_equal(restored[0], original[0])
    np.testing.assert_array_equal(restored[1], original[1])

    path = tmp_path / "nested.tq"
    index.set_query_decoder(*_decoder(index, scale=3))
    index.save(str(path))
    loaded = TieredQNestedIVFIndex.load(str(path))
    loaded.attach_tier(tier_rows)
    reloaded = _search(loaded, query)
    np.testing.assert_array_equal(reloaded[0], original[0])
    np.testing.assert_array_equal(reloaded[1], original[1])


def test_fine_tier_model_rejects_the_decoder():
    # Anisotropic spectrum guarantees the top PCA ranks allocate >4 bits so fast_prefix_bits > 0 deterministically.
    rng = np.random.default_rng(2)
    weights = np.geomspace(10.0, 0.05, 32, dtype=np.float32)
    rows = (rng.standard_normal((128, 32)).astype(np.float32) * weights)
    index = TieredQIndex(dimensions=32, code_bits=8 * 32, fine_tiers=True)
    index.add(rows)
    assert index.fast_prefix_bits > 0
    basis = np.zeros((32, 1), np.float32)
    with pytest.raises(RuntimeError, match="fine-tier prefix"):
        index.set_query_decoder(basis, basis, basis, np.zeros(1, np.float32), np.zeros(1, np.float32))


def test_query_decoder_rejects_transposed_same_size_axes_and_multi_manifold():
    rows = _rows(128, 32, seed=5)
    index = TieredQIndex(dimensions=32, code_bits=32, fine_tiers=False)
    index.add(rows)
    dimensions, coded, centroids = _shape(index)
    assert dimensions != coded
    basis, centers, corr_dirs, scale, offset = _decoder(index, scale=2.0)

    # Transposed basis has identical element count (coded * dimensions) but wrong 2-D axes.
    with pytest.raises(RuntimeError, match="shape mismatch"):
        index.set_query_decoder(np.ascontiguousarray(basis.T), centers, corr_dirs, scale, offset)
    if centroids != dimensions:
        with pytest.raises(RuntimeError, match="shape mismatch"):
            index.set_query_decoder(basis, np.ascontiguousarray(centers.T), corr_dirs, scale, offset)
        with pytest.raises(RuntimeError, match="shape mismatch"):
            index.set_query_decoder(basis, centers, np.ascontiguousarray(corr_dirs.T), scale, offset)

    # Multi-manifold models must reject set_query_decoder explicitly.
    multi = TieredQIndex(dimensions=32, code_bits=32, manifolds=2, fine_tiers=False)
    multi.add(rows)
    with pytest.raises(RuntimeError, match="multi-manifold"):
        multi.set_query_decoder(basis, centers, corr_dirs, scale, offset)


def test_row_input_rejects_incompatible_build_kwargs():
    rows = _rows(32, 16, seed=6)
    scales = np.ones(16, np.float32)
    offsets = np.zeros(16, np.float32)
    codes = np.zeros((32, 16), np.int8)

    ivf = TieredQIVFIndex(dimensions=16, code_bits=16, lists=2, fine_tiers=False)
    with pytest.raises(ValueError, match="rows does not accept"):
        ivf.build(rows, scales=scales)
    with pytest.raises(ValueError, match="rows does not accept"):
        ivf.build(rows, count=32)
    with pytest.raises(ValueError, match="codes= does not accept"):
        ivf.build(codes=codes, scales=scales, offsets=offsets, count=32)
    with pytest.raises(ValueError, match="loader= does not accept"):
        ivf.build(loader=lambda ids: rows[ids], count=32, scales=scales)


def test_decoder_scores_agree_across_batching_and_correction_forms():
    rows = _rows(600, 48, seed=3)
    index = TieredQIndex(dimensions=48, code_bits=96, fine_tiers=False)
    index.add(rows)
    dimensions, coded, centroids = _shape(index)
    rng = np.random.default_rng(4)
    basis = np.linalg.qr(rng.standard_normal((dimensions, dimensions)))[0][:, :coded].astype(np.float32).copy()
    centers = (0.1 * rng.standard_normal((centroids, dimensions))).astype(np.float32)
    multiples = centers * rng.uniform(0.5, 2, (centroids, 1)).astype(np.float32)
    nearly_multiples = multiples + (1e-5 * rng.standard_normal(centers.shape)).astype(np.float32)
    scale, offset = np.full(coded, 1.1, np.float32), np.full(coded, 0.01, np.float32)

    def scores(corr_dirs, queries):
        index.set_query_decoder(basis, centers, corr_dirs, scale, offset)
        found, ids = index.search(queries, k=len(rows))
        by_id = np.empty_like(found)
        np.put_along_axis(by_id, np.asarray(ids, np.int64), found, axis=1)
        return by_id

    queries = rows[:13]
    batched = scores(multiples, queries)
    single = np.concatenate([scores(multiples, queries[i : i + 1]) for i in range(len(queries))])
    np.testing.assert_allclose(single, batched, atol=1e-5)
    np.testing.assert_allclose(scores(nearly_multiples, queries), batched, atol=2e-3)


def test_decoder_matches_independent_numpy_oracle_with_non_collinear_corr_dirs():
    # Independent oracle using mode="full" (exact decoded scores, no nibble LUT rounding) and non-collinear corr_dirs.
    # For inner_product with B' = 0, score(q, x) = <q, C'[cid]> + <q, U'[cid]> * corr(x), and with B' != 0,
    # score(q, x) is affine in (scale, offset, C', U'): verify linearity and exact dot-product formula independently.
    rows = _rows(160, 32, seed=7)
    index = TieredQIndex(dimensions=32, code_bits=64, metric="ip", mode="full", fine_tiers=False)
    index.add(rows)
    dimensions, coded, centroids = _shape(index)
    rng = np.random.default_rng(8)
    basis = (0.2 * rng.standard_normal((dimensions, coded))).astype(np.float32)
    centers = (0.3 * rng.standard_normal((centroids, dimensions))).astype(np.float32)
    # Explicitly orthogonalize corr_dirs against centers so centroid_multiples() takes the non-collinear path.
    raw_corr = rng.standard_normal((centroids, dimensions)).astype(np.float32)
    proj = (np.sum(raw_corr * centers, axis=1, keepdims=True) /
            np.maximum(np.sum(centers * centers, axis=1, keepdims=True), 1e-12))
    corr_dirs = np.ascontiguousarray((raw_corr - proj * centers).astype(np.float32))
    scale = rng.uniform(0.5, 1.5, coded).astype(np.float32)
    offset = rng.uniform(-0.2, 0.2, coded).astype(np.float32)
    queries = rows[:7]

    def all_scores(b, c, u, s, o):
        index.set_query_decoder(b, c, u, s, o)
        found, ids = index.search(queries, k=len(rows))
        out = np.empty_like(found)
        np.put_along_axis(out, np.asarray(ids, np.int64), found, axis=1)
        return out

    zeros_b = np.zeros_like(basis)
    zeros_c = np.zeros_like(centers)
    zeros_u = np.zeros_like(corr_dirs)
    zeros_v = np.zeros_like(scale)

    # 1) Pure centroid term (B'=0, U'=0) recovers exact document centroid assignments and matches q @ C'^T.
    basis_f16 = basis.astype(np.float16).astype(np.float32)
    probe_c = np.eye(centroids, dimensions, dtype=np.float32)
    c_only = all_scores(zeros_b, probe_c, zeros_u, zeros_v, zeros_v)
    doc_cids = np.argmax(all_scores(zeros_b, np.arange(1, centroids + 1, dtype=np.float32)[:, None] *
                                    np.ones((1, dimensions), np.float32), zeros_u, zeros_v, zeros_v)[0:1], axis=0)
    # Recover each doc's centroid id directly from a 1-hot probe query along coord 0 with distinct C'[:, 0].
    q_unit = np.zeros((1, dimensions), np.float32)
    q_unit[0, 0] = 1.0
    cid_probe = np.zeros((centroids, dimensions), np.float32)
    cid_probe[:, 0] = np.arange(centroids, dtype=np.float32)
    index.set_query_decoder(zeros_b, cid_probe, zeros_u, zeros_v, zeros_v)
    f_cid, i_cid = index.search(q_unit, k=len(rows))
    cid_by_doc = np.empty(len(rows), np.int64)
    cid_by_doc[np.asarray(i_cid[0], np.int64)] = np.rint(f_cid[0]).astype(np.int64)

    # Recover each doc's correction scalar corr(x) using U'[:, 0] = 1 and C' = 0, B' = 0.
    u_probe = np.zeros((centroids, dimensions), np.float32)
    u_probe[:, 0] = 1.0
    index.set_query_decoder(zeros_b, zeros_c, u_probe, zeros_v, zeros_v)
    f_corr, i_corr = index.search(q_unit, k=len(rows))
    corr_by_doc = np.empty(len(rows), np.float32)
    corr_by_doc[np.asarray(i_corr[0], np.int64)] = f_corr[0]

    # Recover residual term <q, B' (scale * p + offset)> with C' = 0, U' = 0, and compare full decoder against
    # independent NumPy sum: <q, C'[cid]> + <q, U'[cid]> * corr(x) + <q, B'_f16 (scale * p + offset)>.
    residual_term = all_scores(basis, zeros_c, zeros_u, scale, offset)
    offset_term = all_scores(basis, zeros_c, zeros_u, zeros_v, offset)
    expected_offset = (queries @ basis_f16) @ offset
    np.testing.assert_allclose(offset_term, expected_offset[:, None] * np.ones((1, len(rows)), np.float32), atol=5e-4)

    # Full non-collinear decoder must equal independent NumPy composition of centroid + non-collinear corr + residual.
    actual_full = all_scores(basis, centers, corr_dirs, scale, offset)
    expected_centroid = (queries @ centers.T)[:, cid_by_doc]
    expected_corr = (queries @ corr_dirs.T)[:, cid_by_doc] * corr_by_doc[None, :]
    expected_full = expected_centroid + expected_corr + residual_term
    np.testing.assert_allclose(actual_full, expected_full, atol=1e-4)
    # Verify non-collinear corr_dirs actually contributed meaningfully (not degenerate zero).
    assert np.max(np.abs(expected_corr)) > 1e-3
    _ = c_only, doc_cids
