"""IVF bindings, inline and over an external tier: training from one seeded sample, parity with the flat engine and across tier sources,
the two-step external-tier search, persistence and input validation."""
import numpy as np
import pytest

from tieredq import TieredQIndex, TieredQIVFIndex, TieredQPruning

DIMENSIONS = 32
CODE_BITS = 64
PREFIX_BITS = 32
TOTAL_BITS = 4 * DIMENSIONS
ROWS = 1200
QUERIES = 16
CLUSTERS = 8
LISTS = 16
NPROBE = 4
K = 10
CANDIDATES = 40
PADDING_ID = np.iinfo(np.uint32).max
LAYOUTS = ["prefix_and_suffix", "suffix"]


def clustered(rows, seed):
    """Rows around shared cluster centers with decaying per-dimension variance, so lists and PCA both matter."""
    centers = np.random.default_rng(0).normal(scale=3, size=(CLUSTERS, DIMENSIONS))
    decay = np.exp(-4 * np.arange(DIMENSIONS) / DIMENSIONS)
    noise = np.random.default_rng(seed).normal(size=(rows, DIMENSIONS)) * decay
    return (centers[np.arange(rows) % CLUSTERS] + noise).astype(np.float32)


@pytest.fixture(scope="module")
def data():
    return clustered(ROWS, 1), clustered(QUERIES, 2)


def nested(vectors, layout, **options):
    return external(vectors, **{"scan_bits": PREFIX_BITS, "code_bits": TOTAL_BITS, "lists": LISTS,
                                "refine_rows": layout, **options})


def external(vectors, code_bits, sample=None, refine_path=None, **options):
    index = TieredQIVFIndex(vectors.shape[1], code_bits, refine_path=refine_path, store_refine=refine_path is not None,
                            **options)
    if sample is not None:
        index.train_lists(sample)
    index.build(vectors)
    return index


def assert_same(actual, expected):
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


def assert_matches_batch_row(single, batch, row):
    """A one-query search may use different BLAS kernels than the batch (Accelerate does), so scores agree to ~1 ulp."""
    np.testing.assert_array_equal(single[1], batch[1][row])
    np.testing.assert_allclose(single[0], batch[0][row], rtol=1e-6)


def recall(ids, vectors, queries):
    truth = np.argsort(-(queries @ vectors.T), axis=1)[:, :K]
    return np.mean([len(set(row) & set(true)) / K for row, true in zip(ids, truth)])


def test_ivf_scanning_every_list_matches_the_flat_index(data):
    vectors, queries = data
    ivf = TieredQIVFIndex(DIMENSIONS, CODE_BITS)
    ivf.build(vectors)
    flat = TieredQIndex(DIMENSIONS, CODE_BITS, max_scan_bits=4)  # the IVF's 2-bit codec defaults
    flat.add(vectors)
    assert len(ivf) == ROWS and ivf.code_bits == flat.code_bits and ivf.metric == "ip"
    scores, ids = ivf.search(queries, k=K, nprobe=ivf.lists)
    flat_scores, flat_ids = flat.search(queries, k=K)
    np.testing.assert_array_equal(ids, flat_ids)
    np.testing.assert_allclose(scores, flat_scores, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bits, options", [(CODE_BITS, {"max_scan_bits": 3}), (6 * DIMENSIONS, {})])
def test_ivf_codec_options_match_the_flat_index(data, bits, options):
    vectors, queries = data
    ivf = TieredQIVFIndex(DIMENSIONS, bits, **options)
    ivf.build(vectors)
    flat = TieredQIndex(DIMENSIONS, bits, **options)
    flat.add(vectors)
    scores, ids = ivf.search(queries, k=K, nprobe=ivf.lists)
    flat_scores, flat_ids = flat.search(queries, k=K)
    np.testing.assert_array_equal(ids, flat_ids)
    np.testing.assert_allclose(scores, flat_scores, rtol=1e-5, atol=1e-5)


def test_ivf_fine_tiers_match_the_flat_index_and_round_trip(tmp_path):
    rng = np.random.default_rng(3)
    steep = 0.85 ** np.arange(DIMENSIONS)  # steep enough that 8 bits/dim allocates codes past the 8-bit prefix
    vectors = (rng.normal(size=(ROWS, DIMENSIONS)) * steep).astype(np.float32)
    queries = (rng.normal(size=(QUERIES, DIMENSIONS)) * steep).astype(np.float32)
    bits = 8 * DIMENSIONS
    ivf = TieredQIVFIndex(DIMENSIONS, bits, lists=LISTS)
    flat = TieredQIndex(DIMENSIONS, bits)
    ivf.build(vectors)
    flat.add(vectors)
    assert flat.fast_prefix_bits == 8
    scores, ids = ivf.search(queries, k=K, nprobe=ivf.lists)
    flat_scores, flat_ids = flat.search(queries, k=K)
    np.testing.assert_array_equal(ids, flat_ids)
    np.testing.assert_allclose(scores, flat_scores, rtol=1e-5, atol=1e-5)
    path = str(tmp_path / "fine-ivf.tq")
    ivf.save(path)
    assert_same(TieredQIVFIndex.load(path).search(queries, k=K, nprobe=NPROBE), ivf.search(queries, k=K, nprobe=NPROBE))


def test_ivf_search_shapes_padding_pruning_and_persistence(data, tmp_path):
    vectors, queries = data
    ivf = TieredQIVFIndex(DIMENSIONS, CODE_BITS, lists=LISTS)
    ivf.build(vectors)
    assert ivf.lists == LISTS and ivf.storage_bytes > 0
    assignment = ivf.list_assignment()
    assert assignment.dtype == np.uint32 and assignment.shape == (ROWS,) and assignment.max() < LISTS

    scores, ids = ivf.search(queries, k=K, nprobe=NPROBE)
    assert scores.shape == ids.shape == (QUERIES, K) and ids.dtype == np.uint64
    assert np.all(scores[:, :-1] >= scores[:, 1:])
    single = ivf.search(queries[0], k=K, nprobe=NPROBE)
    assert_same(single, (scores[0], ids[0]))
    assert_same(ivf.search(queries, k=K, nprobe=NPROBE, pruning=TieredQPruning()), (scores, ids))

    _, everything = ivf.search(queries, k=ROWS, nprobe=1)  # probes more lists until every slot is filled
    np.testing.assert_array_equal(np.sort(everything, axis=1), np.tile(np.arange(ROWS), (QUERIES, 1)))

    path = tmp_path / "index.tqivf"
    ivf.save(path)
    loaded = TieredQIVFIndex.load(path)
    assert loaded.lists == LISTS
    assert_same(loaded.search(queries, k=K, nprobe=NPROBE), (scores, ids))
    np.testing.assert_array_equal(loaded.list_assignment(), assignment)


def test_ivf_trained_lists_stay_fixed_across_builds(data):
    vectors, _ = data
    ivf = TieredQIVFIndex(DIMENSIONS, CODE_BITS, lists=LISTS)
    ivf.train_lists(vectors[: ROWS // 2])
    ivf.build(vectors)
    reference = TieredQIVFIndex(DIMENSIONS, CODE_BITS, lists=LISTS)
    reference.train_lists(vectors[: ROWS // 2])
    reference.build(vectors[ROWS // 2:])
    np.testing.assert_array_equal(ivf.list_assignment()[ROWS // 2:], reference.list_assignment())


def test_ivf_rejects_bad_inputs(data):
    vectors, queries = data
    ivf = TieredQIVFIndex(DIMENSIONS, CODE_BITS)
    with pytest.raises(RuntimeError, match="build"):
        ivf.search(queries, k=K, nprobe=NPROBE)
    with pytest.raises(ValueError, match="metric"):
        TieredQIVFIndex(DIMENSIONS, CODE_BITS, metric="hamming")
    with pytest.raises(TypeError):
        ivf.build(vectors.astype(np.float64))
    ivf.build(vectors)
    with pytest.raises(ValueError, match="width"):
        ivf.search(queries[:, :-1].copy(), k=K, nprobe=NPROBE)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_nested_tier_sources_and_round_trips_answer_identically(data, layout, tmp_path):
    vectors, queries = data
    index = nested(vectors, layout)
    assert index.refine_rows == layout and not index.has_refine_rows
    assert index.scan_bits <= index.code_bits and index.lists == LISTS
    with pytest.raises(RuntimeError, match="refine rows"):
        index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES)

    tier = index.encode_refine(vectors)
    assert tier.dtype == np.uint8 and tier.shape == (ROWS, index.refine_bytes_per_vector)
    chunked = np.concatenate([index.encode_refine(vectors[first:first + 500], first) for first in range(0, ROWS, 500)])
    np.testing.assert_array_equal(chunked, tier)

    index.attach_refine(tier)
    assert index.has_refine_rows
    expected = index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES)
    assert expected[0].shape == (QUERIES, K)
    assert_matches_batch_row(index.search(queries[0], k=K, nprobe=NPROBE, candidates=CANDIDATES), expected, 0)

    path = tmp_path / "tier.rows"
    index.write_refine(path, vectors)
    for reads in ("cached", "direct"):
        index.attach_refine(path, reads=reads, queue_depth=8)
        assert_same(index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), expected)

    restored = TieredQIVFIndex.from_bytes(index.to_bytes())
    restored.attach_refine(str(path))
    assert_same(restored.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), expected)
    saved = tmp_path / "index.tqnested"
    index.save(saved)
    loaded = TieredQIVFIndex.load(saved)
    assert loaded.refine_rows == layout and loaded.refine_path == str(path)
    assert_same(loaded.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), expected)
    loaded.attach_refine(tier)
    assert_same(loaded.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), expected)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_two_step_search_over_an_external_tier_matches_search(data, layout):
    vectors, queries = data
    index = nested(vectors, layout)
    tier = index.encode_refine(vectors)
    index.attach_refine(tier)
    expected = index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES)

    ids = index.candidates(queries, CANDIDATES, nprobe=NPROBE)
    assert ids.shape == (QUERIES, CANDIDATES)
    fetched = np.zeros(ids.shape + (index.refine_bytes_per_vector,), np.uint8)
    found = ids != PADDING_ID
    fetched[found] = tier[ids[found]]
    assert_same(index.rescore(queries, ids, fetched, k=K), expected)
    assert_matches_batch_row(index.rescore(queries[0], ids[0], fetched[0], k=K), expected, 0)

    with pytest.raises(ValueError, match="refine row"):
        index.rescore(queries, ids, fetched[:, :, :-1].copy(), k=K)
    out_of_range = ids.copy()
    out_of_range[0, 0] = ROWS
    with pytest.raises(RuntimeError, match="range"):
        index.rescore(queries, out_of_range, fetched, k=K)


def sq8(vectors):
    """Per-dimension int8 codes with their scales and offsets: decoded = codes * scales + offsets."""
    low, high = vectors.min(axis=0), vectors.max(axis=0)
    scales = (np.maximum(high - low, 1e-6) / 255).astype(np.float32)
    offsets = (low + 128 * scales).astype(np.float32)
    codes = np.clip(np.rint((vectors - offsets) / scales), -128, 127).astype(np.int8)
    return codes, scales, offsets


def test_exact_stage_ranks_the_candidates_exactly_from_ram_and_file(data, tmp_path):
    vectors, queries = data
    index = nested(vectors, "suffix")
    index.attach_refine(index.encode_refine(vectors))
    codes, scales, offsets = sq8(vectors)
    decoded = codes.astype(np.float32) * scales + offsets
    assert not index.has_exact
    index.attach_exact(codes, scales, offsets, finals=CANDIDATES)
    assert index.has_exact and index.finals == CANDIDATES
    scores, ids = index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES)

    candidates = index.candidates(queries, CANDIDATES, nprobe=NPROBE)
    for row, query in enumerate(queries):
        found = candidates[row][candidates[row] != PADDING_ID]
        exact = decoded[found].astype(np.float64) @ query.astype(np.float64)
        order = np.lexsort((found, -exact))[:K]
        np.testing.assert_array_equal(ids[row], found[order])
        np.testing.assert_allclose(scores[row], exact[order], rtol=1e-5, atol=1e-5)

    path = tmp_path / "sq8.rows"
    TieredQIVFIndex.write_sq8_rows(path, codes)
    for reads in ("cached", "direct"):
        index.attach_exact(path, scales, offsets, finals=CANDIDATES, reads=reads, queue_depth=8)
        assert_same(index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), (scores, ids))

    index.detach_exact()
    assert not index.has_exact
    with pytest.raises(RuntimeError, match="exact row"):
        index.attach_exact(codes[:-1].copy(), scales, offsets, finals=CANDIDATES)
    with pytest.raises(RuntimeError, match="scale"):
        index.attach_exact(codes, scales[:-1].copy(), offsets, finals=CANDIDATES)


def test_nested_rescoring_beats_the_prefix_scan(data):
    vectors, queries = data
    index = nested(vectors, "suffix")
    index.attach_refine(index.encode_refine(vectors))
    prefix_ids = index.candidates(queries, K, nprobe=NPROBE)
    _, nested_ids = index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES)
    assert recall(nested_ids, vectors, queries) > recall(prefix_ids, vectors, queries)


def test_explicit_sample_trains_the_same_model_and_fixes_the_lists(data):
    vectors, queries = data
    def results(index, rows):
        index.attach_refine(index.encode_refine(rows))
        return (index.candidates(queries, CANDIDATES, nprobe=NPROBE),
                index.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES))

    implicit = nested(vectors, "suffix")
    explicit = nested(vectors, "suffix", sample=vectors)
    np.testing.assert_array_equal(explicit.encode_refine(vectors), implicit.encode_refine(vectors))
    ids, hits = results(implicit, vectors)
    explicit_ids, explicit_hits = results(explicit, vectors)
    np.testing.assert_array_equal(explicit_ids, ids)
    assert_same(explicit_hits, hits)

    earlier, rows = np.split(vectors, 2)
    later = nested(rows, "suffix", sample=earlier)
    ids, hits = results(later, rows)
    for index in (later, nested(rows, "suffix", sample=earlier)):
        repeated_ids, repeated_hits = results(index, rows)
        np.testing.assert_array_equal(repeated_ids, ids)
        assert_same(repeated_hits, hits)
    default_ids, default_hits = results(nested(rows, "suffix"), rows)
    assert not np.array_equal(default_ids, ids)
    assert not np.array_equal(default_hits[0], hits[0])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("manifolds", [1, 2])
def test_nested_single_pass_tier_path_matches_write_tier(data, tmp_path, layout, manifolds):
    vectors, queries = data
    path = tmp_path / "single.rows"
    reference = tmp_path / "two.rows"
    single = nested(vectors, layout, manifolds=manifolds, refine_path=path)
    two = nested(vectors, layout, manifolds=manifolds)
    two.write_refine(reference, vectors)
    assert path.read_bytes() == reference.read_bytes()
    single.attach_refine(path)
    two.attach_refine(reference)
    assert_same(single.search(queries, k=K, nprobe=NPROBE), two.search(queries, k=K, nprobe=NPROBE))


@pytest.mark.parametrize("metric", ["ip", "cosine", "l2"])
@pytest.mark.parametrize("manifolds", [2, 0])
def test_nested_multi_manifold_metrics(data, tmp_path, metric, manifolds):
    vectors, queries = data
    index = nested(vectors, "suffix", metric=metric, manifolds=manifolds)
    tier = index.encode_refine(vectors)
    index.attach_refine(tier)
    options = dict(k=K, nprobe=NPROBE, candidates=CANDIDATES)
    expected = index.search(queries, **options)
    ids = index.candidates(queries, CANDIDATES, nprobe=NPROBE)
    fetched = np.zeros(ids.shape + (index.refine_bytes_per_vector,), np.uint8)
    found = ids != PADDING_ID
    fetched[found] = tier[ids[found]]
    assert_same(index.rescore(queries, ids, fetched, k=K), expected)

    path = tmp_path / "tier.rows"
    index.write_refine(path, vectors)
    restored = TieredQIVFIndex.from_bytes(index.to_bytes())
    for reads in ("cached", "direct"):
        restored.attach_refine(path, reads=reads, queue_depth=8)
        assert_same(restored.search(queries, **options), expected)

    codes, scales, offsets = sq8(vectors)
    for model in (index, restored):
        model.attach_exact(codes, scales, offsets, finals=CANDIDATES)
    assert_same(restored.search(queries, **options), index.search(queries, **options))


@pytest.mark.parametrize("version", [2, 3, 4])
def test_nested_rejects_retired_payloads(version):
    with pytest.raises(RuntimeError, match=f"version {version}"):
        TieredQIVFIndex.from_bytes(version.to_bytes(8, "little"))


def test_nested_rejects_bad_inputs(data, tmp_path):
    vectors, _ = data
    with pytest.raises(ValueError, match="refine_rows"):
        nested(vectors, "prefix")
    index = nested(vectors, "suffix")
    with pytest.raises(RuntimeError, match="refine rows"):
        index.attach_refine(np.zeros((ROWS, 1), np.uint8))
    with pytest.raises(ValueError, match="reads"):
        index.attach_refine(tmp_path / "tier.rows", reads="mmap")
    with pytest.raises(ValueError, match="one row per indexed vector"):
        index.write_refine(tmp_path / "tier.rows", vectors[:-1])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("metric", ["ip", "cosine"])
@pytest.mark.parametrize("scan_bits", [1, 2 * DIMENSIONS])
def test_nested_fine_suffix_round_trips(tmp_path, layout, metric, scan_bits):
    rng = np.random.default_rng(3)
    vectors = (rng.normal(size=(ROWS, DIMENSIONS)) * 0.85 ** np.arange(DIMENSIONS)).astype(np.float32)
    queries = (rng.normal(size=(QUERIES, DIMENSIONS)) * 0.85 ** np.arange(DIMENSIONS)).astype(np.float32)
    options = dict(scan_bits=scan_bits, code_bits=8 * DIMENSIONS, lists=LISTS,
                   refine_rows=layout, metric=metric, manifolds=1)
    baseline = external(vectors, max_tier_bits=8, **options)
    fine = external(vectors, max_tier_bits=12, **options)
    assert baseline.max_refinement_bits <= 8 < fine.max_refinement_bits <= 12
    ids = fine.candidates(queries, k=CANDIDATES, nprobe=NPROBE)
    tier = fine.encode_refine(vectors)
    fine.attach_refine(tier)
    expected = fine.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES)
    assert np.isfinite(expected[0]).all()
    assert_same(fine.rescore(queries, ids, tier[ids], k=K), expected)
    restored = TieredQIVFIndex.from_bytes(fine.to_bytes())
    assert restored.max_refinement_bits == fine.max_refinement_bits
    np.testing.assert_array_equal(restored.encode_refine(vectors), tier)
    restored.attach_refine(tier)
    assert_same(restored.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), expected)
    path = tmp_path / "fine-tier.rows"
    fine.write_refine(path, vectors)
    restored.attach_refine(path)
    assert_same(restored.search(queries, k=K, nprobe=NPROBE, candidates=CANDIDATES), expected)


@pytest.mark.parametrize("cap", [0, 13])
def test_nested_fine_suffix_rejects_invalid_cap(data, cap):
    with pytest.raises(RuntimeError, match="max tier bits"):
        nested(data[0], "suffix", max_tier_bits=cap)


def test_ivf_rejects_removed_fine_tiers_kwarg():
    with pytest.raises(TypeError):
        TieredQIVFIndex(DIMENSIONS, CODE_BITS, fine_tiers=False)


def test_four_bit_flat_and_ivf_round_trip(tmp_path):
    rng = np.random.default_rng(97)
    d, n = 256, 2048
    vectors = rng.normal(size=(n, d)).astype(np.float32)
    queries = rng.normal(size=(8, d)).astype(np.float32)
    flat = TieredQIndex(d, 4 * d, max_tier_bits=8)
    flat.add(vectors)
    flat_path = tmp_path / "flat4.tq"
    flat.save(flat_path)
    flat_loaded = TieredQIndex.load(flat_path)
    assert flat_loaded.bytes_per_vector == flat.bytes_per_vector
    assert flat_loaded.to_bytes() == flat.to_bytes()
    assert_same(flat_loaded.search(queries, k=K), flat.search(queries, k=K))

    ivf = TieredQIVFIndex(d, 4 * d, lists=16, max_tier_bits=8)
    ivf.build(vectors)
    ivf_path = tmp_path / "ivf4.tq"
    ivf.save(ivf_path)
    ivf_loaded = TieredQIVFIndex.load(ivf_path)
    assert ivf.scan_bits == ivf.code_bits and ivf_loaded.scan_bits == ivf.code_bits
    assert ivf_loaded.to_bytes() == ivf.to_bytes()
    assert_same(ivf_loaded.search(queries, k=K, nprobe=8), ivf.search(queries, k=K, nprobe=8))


def test_inline_split_and_candidates(data):
    vectors, queries = data
    index = TieredQIVFIndex(DIMENSIONS, TOTAL_BITS, lists=LISTS, scan_bits=PREFIX_BITS)
    index.build(vectors)
    assert not index.has_refine_rows and index.scan_bits < index.code_bits
    options = dict(k=K, nprobe=LISTS)
    exact = index.search(queries, candidates=ROWS, **options)
    assert recall(exact[1], vectors, queries) >= recall(index.search(queries, candidates=K, **options)[1], vectors, queries)
    restored = TieredQIVFIndex.from_bytes(index.to_bytes())
    assert_same(restored.search(queries, candidates=CANDIDATES, **options),
                index.search(queries, candidates=CANDIDATES, **options))
    with pytest.raises(ValueError, match="candidates"):
        index.search(queries, candidates=K - 1, **options)
    with pytest.raises(RuntimeError, match="inline"):
        index.encode_refine(vectors)
    with pytest.raises(ValueError, match="refine_path"):
        TieredQIVFIndex(DIMENSIONS, TOTAL_BITS, refine_path="unused.rows", store_refine=False)
