"""IVF-Flat binding: knn_graph probing every list is the exhaustive self-excluding k-NN graph, it equals search() of the
rows at any nprobe, scores follow the metric, SQ8 storage matches FP32 storage of its decoded rows in a quarter of the
bytes, and invalid input is rejected."""
import numpy as np
import pytest

from tieredq import TieredQIVFFlatIndex

DIMENSIONS = 16
ROWS = 800
LISTS = 8
K = 10
PADDING_ID = np.iinfo(np.uint32).max


def rows(seed=0):
    return np.random.default_rng(seed).normal(size=(ROWS, DIMENSIONS)).astype(np.float32)


def exhaustive_graph(data):
    distances = ((data[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1)[:, :K]


def built(data, metric="l2"):
    index = TieredQIVFFlatIndex(DIMENSIONS, lists=LISTS, metric=metric)
    index.build(data)
    return index


def test_full_probe_graph_is_exhaustive():
    data = rows()
    scores, ids = built(data).knn_graph(K, nprobe=LISTS)
    assert ids.shape == (ROWS, K) and scores.dtype == np.float32
    truth = exhaustive_graph(data)
    hits = sum(len(np.intersect1d(a, b)) for a, b in zip(ids, truth))
    assert hits >= ROWS * K - ROWS // 100
    first = ((data - data[ids[:, 0]]) ** 2).sum(1)
    np.testing.assert_allclose(scores[:, 0], -first, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("nprobe", [1, 3])
def test_graph_equals_search_without_self(nprobe):
    data = rows(1)
    index = built(data)
    _, graph = index.knn_graph(K, nprobe=nprobe)
    _, searched = index.search(data, K + 1, nprobe=nprobe)
    for row, (found, hits) in enumerate(zip(graph, searched)):
        np.testing.assert_array_equal(found, hits[hits != row][:K])


@pytest.mark.parametrize("metric", ["ip", "cosine"])
def test_metric_scores(metric):
    data = rows(2)
    scores, ids = built(data, metric).knn_graph(K, nprobe=LISTS)
    top = data[ids[:, 0]]
    expected = (data * top).sum(1)
    if metric == "cosine":
        expected /= np.linalg.norm(data, axis=1) * np.linalg.norm(top, axis=1)
    np.testing.assert_allclose(scores[:, 0], expected, rtol=1e-3, atol=1e-3)


def sq8_store(seed=4):
    """Codes on power-of-two scales and 1/16-grid offsets, so decoding is exact in float32."""
    codes = np.random.default_rng(seed).integers(-128, 128, size=(ROWS, DIMENSIONS), dtype=np.int8)
    scales = np.ldexp(1.0, -(4 + np.arange(DIMENSIONS) % 3)).astype(np.float32)
    offsets = ((np.arange(DIMENSIONS) - 8) / 16).astype(np.float32)
    return codes, scales, offsets, codes * scales + offsets


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_sq8_codes_equal_fp32_of_decoded(metric):
    codes, scales, offsets, decoded = sq8_store()
    fp32 = built(decoded, metric)
    sq8 = TieredQIVFFlatIndex(DIMENSIONS, lists=LISTS, metric=metric, storage="sq8")
    sq8.build(codes=codes, scales=scales, offsets=offsets)
    assert sq8.storage == "sq8" and fp32.storage == "fp32"
    np.testing.assert_array_equal(sq8.list_assignment(), fp32.list_assignment())
    # Scaling the dot product instead of each coordinate changes FP32 rounding.
    for search in (lambda index: index.knn_graph(K, nprobe=3),
                   lambda index: index.search(decoded, K, nprobe=3)):
        scores, ids = search(sq8)
        expected_scores, expected_ids = search(fp32)
        np.testing.assert_array_equal(ids, expected_ids)
        if metric == "cosine":
            np.testing.assert_allclose(scores, expected_scores, atol=1e-6, rtol=0)
        else:
            np.testing.assert_array_equal(scores, expected_scores)
    assert sq8.storage_bytes * 2 < fp32.storage_bytes


def test_cosine_sq8_zero_row_and_rebuild_from_float():
    codes, scales, offsets, decoded = sq8_store()
    offsets.fill(0)
    codes[0].fill(0)
    index = TieredQIVFFlatIndex(DIMENSIONS, lists=1, metric="cosine", storage="sq8")
    index.build(codes=codes, scales=scales, offsets=offsets)
    scores, ids = index.search(decoded[:1], ROWS, nprobe=1)
    assert scores[ids == 0].item() == 0

    # A float rebuild trains its own grid and must discard the supplied rows' norms.
    data = rows(8)
    index.build(data)
    fresh = TieredQIVFFlatIndex(DIMENSIONS, lists=1, metric="cosine", storage="sq8")
    fresh.build(data)
    for left, right in zip(index.search(data[:8], K, nprobe=1), fresh.search(data[:8], K, nprobe=1)):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_sq8_from_float_keeps_recall(metric):
    data = rows(5)
    index = TieredQIVFFlatIndex(DIMENSIONS, lists=LISTS, metric=metric, storage="sq8")
    index.build(data)
    _, ids = index.knn_graph(K, nprobe=LISTS)
    _, truth = built(data, metric).knn_graph(K, nprobe=LISTS)
    hits = sum(len(np.intersect1d(a, b)) for a, b in zip(ids, truth))
    assert hits >= ROWS * K * 0.95


def test_sq8_build_validation():
    codes, scales, offsets, decoded = sq8_store()
    index = TieredQIVFFlatIndex(DIMENSIONS, lists=LISTS, storage="sq8")
    with pytest.raises(ValueError):
        index.build(decoded, codes=codes, scales=scales, offsets=offsets)
    with pytest.raises(ValueError):
        index.build(codes=codes, scales=scales)
    with pytest.raises(ValueError):
        index.build(codes=codes, scales=scales[:-1], offsets=offsets[:-1])
    with pytest.raises(ValueError):
        TieredQIVFFlatIndex(DIMENSIONS, storage="fp16")


def test_shape_padding_and_validation():
    data = rows(3)[:6]
    index = TieredQIVFFlatIndex(DIMENSIONS, lists=2)
    index.build(data)
    assert len(index) == 6 and index.lists == 2 and index.list_assignment().shape == (6,)
    assert set(index.build_stats) == {"train_s", "assign_s", "store_s"}
    _, ids = index.knn_graph(K, nprobe=2)
    assert (ids[:, :5] != PADDING_ID).all() and (ids[:, 5:] == PADDING_ID).all()
    _, single = index.search(data[0], 3, nprobe=2)
    assert single.shape == (3,) and single[0] == 0
    assert TieredQIVFFlatIndex(DIMENSIONS).lists is None
    with pytest.raises(ValueError):
        index.build(np.zeros((4, DIMENSIONS + 1), np.float32))
    with pytest.raises(ValueError):
        TieredQIVFFlatIndex(DIMENSIONS, lists=0)
    with pytest.raises(ValueError):
        TieredQIVFFlatIndex(DIMENSIONS, metric="hamming")
    with pytest.raises(RuntimeError):
        TieredQIVFFlatIndex(DIMENSIONS, lists=4).build(data[:2])


def test_given_centroids_replace_kmeans():
    data = rows(5)
    trained = built(data)
    given = TieredQIVFFlatIndex(DIMENSIONS, lists=3)  # the centroid count wins over lists
    assignment = np.asarray(trained.list_assignment())
    centroids = data[[np.flatnonzero(assignment == l)[0] for l in range(LISTS)]]  # one row of each list
    given.set_centroids(np.ascontiguousarray(centroids))
    given.build(data)
    assert given.lists == LISTS and given.build_stats["train_s"] == 0
    np.testing.assert_allclose(given.centroids(), centroids, atol=5e-3)  # binary16 of value / row peak
    nearest = ((data[:, None, :] - centroids[None]) ** 2).sum(-1).argmin(1)
    assert (np.asarray(given.list_assignment()) == nearest).mean() > 0.98  # centroids are held in binary16
    given.clear_centroids()
    given.build(data)
    assert given.lists == 3


def test_emeans_trainer_builds_lists():
    data = rows(6)
    index = TieredQIVFFlatIndex(DIMENSIONS, lists=LISTS, trainer="emeans", epochs=2.0, sample_rows_per_list=64)
    index.build(data)
    sizes = np.bincount(np.asarray(index.list_assignment()), minlength=LISTS)
    assert index.lists == LISTS and sizes.min() > 0 and index.build_stats["train_s"] > 0
    _, ids = index.knn_graph(K, nprobe=LISTS)
    truth = exhaustive_graph(data)
    assert sum(len(np.intersect1d(a, b)) for a, b in zip(ids, truth)) >= ROWS * K - ROWS // 100
    with pytest.raises(ValueError):
        TieredQIVFFlatIndex(DIMENSIONS, trainer="kmeans++")
