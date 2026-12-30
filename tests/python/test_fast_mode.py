"""Fast-only construction owns one representation and persists its search/append semantics."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tieredq import TieredQIndex

DIMENSIONS = 32
INITIAL_ROWS = 257
CODE_WORD_BITS = 32
CODE_WORD_BYTES = 4
FAST_PAYLOAD_VERSION = 8
LIVE_ROWS_BYTES = 64  # ids by row number, nothing deleted, and the training fit, before the fast payload
FAST_METADATA_BYTES = 2 * np.dtype(np.float16).itemsize + np.dtype(np.uint8).itemsize


def assert_same(actual, expected):
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("code_bits", [DIMENSIONS, DIMENSIONS * 8])
def test_fast_only_search_storage_append_and_roundtrip(code_bits, tmp_path):
    rows = np.random.default_rng(13).normal(size=(INITIAL_ROWS * 2, DIMENSIONS)).astype(np.float32)
    fast = TieredQIndex(DIMENSIONS, code_bits, mode="fast", fine_tiers=False)
    exact = TieredQIndex(dimensions=DIMENSIONS, code_bits=code_bits, mode="full")
    assert fast.mode == "fast" and exact.mode == "full"
    assert fast.storage_bytes == 0
    with pytest.raises(AttributeError):
        fast.mode = "full"
    fast.add(rows[:INITIAL_ROWS])
    exact.add(rows[:INITIAL_ROWS])
    planes_bytes = exact.storage_bytes
    exact.build_fast_scan()
    if not exact.has_fast_scan:
        pytest.skip("reference cache unavailable on this CPU")
    assert fast.has_fast_scan
    assert exact.storage_bytes > planes_bytes
    assert fast.storage_bytes > 0
    if code_bits == DIMENSIONS * 8:
        assert fast.storage_bytes < exact.storage_bytes
    before = fast.storage_bytes
    fast.build_fast_scan()
    assert fast.storage_bytes == before
    queries = rows[:17]
    for k in (0, 1, 10, len(fast) + 1):
        assert_same(fast.search(queries, k=k), fast.search_fast(queries, k=k))
        assert_same(fast.search(queries[0], k=k), tuple(a[0] for a in fast.search(queries, k=k)))
    for name, index in (("exact", exact), ("fast", fast)):
        path = str(tmp_path / f"{name}.tq")
        index.save(path)
        loaded = TieredQIndex.load(path)
        assert loaded.mode == index.mode
        assert_same(loaded.search(queries), index.search(queries))
    path = str(tmp_path / "fast.tq")
    loaded = TieredQIndex.load(path)
    for index in (fast, loaded, exact):
        index.add(rows[INITIAL_ROWS:])
    exact.build_fast_scan()
    assert loaded.has_fast_scan and fast.has_fast_scan
    if code_bits == DIMENSIONS * 8:
        _, actual_ids = fast.search(queries)
        _, expected_ids = exact.search_fast(queries)
        overlap = sum(len(set(a) & set(b)) for a, b in zip(actual_ids, expected_ids))
        assert overlap >= len(queries) * (actual_ids.shape[1] - 1)
    assert_same(loaded.search(queries), fast.search(queries))
    loaded.save(path)
    assert_same(TieredQIndex.load(path).search(queries), fast.search(queries))


def test_failed_append_empty_shapes_and_concurrent_calls():
    rows = np.random.default_rng(31).normal(size=(INITIAL_ROWS, DIMENSIONS)).astype(np.float32)
    index = TieredQIndex(dimensions=DIMENSIONS, code_bits=64, mode="fast")
    index.add(rows)
    expected = index.search(rows[:3])
    storage = index.storage_bytes
    index.add(rows[:0])
    with pytest.raises(RuntimeError):
        index.add(np.full_like(rows[:1], np.nan))
    assert len(index) == INITIAL_ROWS and index.storage_bytes == storage
    assert_same(index.search(rows[:3]), expected)
    assert index.search(rows[:0])[0].shape == (0, 10)
    invalid = rows[:17].copy()
    invalid[-1, 0] = np.inf
    with pytest.raises(RuntimeError, match="nonfinite"):
        index.search(invalid)

    def operation(task):
        if task % 3 == 0:
            index.add(rows[:1])
        else:
            scores, ids = index.search(rows[:3])
            assert scores.shape == ids.shape == (3, 10)
            assert np.isfinite(scores).all()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(operation, range(18)))
    assert len(index) == INITIAL_ROWS + 6 and index.has_fast_scan


# Budgets whose widest learned tier has 5 or 6 bits (wider budgets add 7-bit tiers).
MID_WIDTH_CODE_BITS = [DIMENSIONS * 4 + 8, DIMENSIONS * 5 + 16]


@pytest.mark.parametrize("code_bits", MID_WIDTH_CODE_BITS)
def test_mid_width_models_store_nibble_prefixes(code_bits, tmp_path):
    check_wide_split(code_bits, "ip", tmp_path)


def test_l2_wide_models_store_nibble_prefixes(tmp_path):
    check_wide_split(DIMENSIONS * 5, "l2", tmp_path)


def check_wide_split(code_bits, metric, tmp_path):
    import struct

    rows = np.random.default_rng(37).normal(size=(INITIAL_ROWS, DIMENSIONS)).astype(np.float32)
    index = TieredQIndex(DIMENSIONS, code_bits, metric=metric, mode="fast", fine_tiers=False)
    index.add(rows)
    path = tmp_path / "index.tq"
    index.save(str(path))
    data = path.read_bytes()
    payload = struct.unpack_from("<Q", data, 32)[0] + LIVE_ROWS_BYTES
    version, flags = struct.unpack_from("<II", data, payload)
    assert version == FAST_PAYLOAD_VERSION and flags & 2
    queries = rows[:16]
    hits = index.search(queries, k=10)
    assert_same(TieredQIndex.load(str(path)).search(queries, k=10), hits)
    scores, ids = hits
    all_scores, all_ids = index.search(queries, k=len(index))
    for row, candidates in enumerate(ids):
        assert len(set(candidates) & set(all_ids[row, :10])) >= 9
        by_id = all_scores[row, np.argsort(all_ids[row])]
        np.testing.assert_allclose(scores[row], by_id[candidates], rtol=1e-5, atol=1e-5)


def test_l2_wide_models_use_zero_ram_split():
    rng = np.random.default_rng(29)
    rows = rng.normal(size=(INITIAL_ROWS, DIMENSIONS)).astype(np.float32)
    queries = rng.normal(size=(16, DIMENSIONS)).astype(np.float32)
    split = TieredQIndex(dimensions=DIMENSIONS, code_bits=DIMENSIONS * 5, mode="fast", metric="l2")
    exact = TieredQIndex(dimensions=DIMENSIONS, code_bits=DIMENSIONS * 5, mode="full", metric="l2")
    split.add(rows)
    exact.add(rows)
    packed_bpv = -(-split.code_bits // CODE_WORD_BITS) * CODE_WORD_BYTES + FAST_METADATA_BYTES
    assert split.bytes_per_vector <= packed_bpv + 1
    s_scores, s_ids = split.search(queries, k=10)
    e_scores, e_ids = exact.search(queries, k=10)
    overlap = sum(len(set(s_ids[i].tolist()) & set(e_ids[i].tolist())) for i in range(len(queries))) / (len(queries) * 10)
    assert overlap >= 0.95
    assert np.allclose(s_scores[:, 0], e_scores[:, 0], rtol=1e-2, atol=1e-2)


def rewrite_payload_checksum(data):
    import struct

    payload_offset = struct.unpack_from("<Q", data, 32)[0]
    value = 14695981039346656037
    for byte in data[payload_offset:]:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    struct.pack_into("<Q", data, 64, value)


@pytest.mark.parametrize("corruption", [
    2, 3, 4, 5, 6, 7, 999, "unknown_flag", "external_fine", "custom_split",
    "implicit_centroid", "length", "nonfinite", "centroid", "trailing",
])
def test_rejects_malformed_fast_only_files(tmp_path, corruption):
    import struct

    rows = np.random.default_rng(41).normal(size=(INITIAL_ROWS, DIMENSIONS)).astype(np.float32)
    index = TieredQIndex(dimensions=DIMENSIONS, code_bits=3 * DIMENSIONS, mode="fast", max_scan_bits=4, fine_tiers=False)
    index.add(rows)
    path = tmp_path / "index.tq"
    index.save(str(path))
    data = bytearray(path.read_bytes())
    payload = struct.unpack_from("<Q", data, 32)[0] + LIVE_ROWS_BYTES
    assert struct.unpack_from("<II", data, payload) == (FAST_PAYLOAD_VERSION, 0)
    padded = struct.unpack_from("<Q", data, payload + 8)[0]
    invalid_flags = {"unknown_flag": 0x8000, "external_fine": 8, "custom_split": 16, "implicit_centroid": 1}
    if isinstance(corruption, int):
        struct.pack_into("<I", data, payload, corruption)
    elif corruption in invalid_flags:
        struct.pack_into("<I", data, payload + 4, invalid_flags[corruption])
    elif corruption == "length":
        struct.pack_into("<Q", data, payload + 8, padded + 1)
    elif corruption == "nonfinite":
        struct.pack_into("<H", data, payload + 16, 0x7E00)  # binary16 NaN
    elif corruption == "centroid":
        data[payload + 32 + padded * 4] = 255
    else:
        data.append(0)
        struct.pack_into("<Q", data, 40, len(data) - payload + LIVE_ROWS_BYTES)
    rewrite_payload_checksum(data)
    path.write_bytes(data)
    if isinstance(corruption, int):
        message = "unsupported fast payload version"
    elif corruption == "implicit_centroid":
        message = "unexpected implicit-centroid fast payload"
    elif corruption in invalid_flags:
        message = "invalid fast payload flags"
    else:
        message = {
            "length": "invalid fast metadata length",
            "nonfinite": "nonfinite fast metadata",
            "centroid": "invalid fast centroid id",
            "trailing": "trailing fast payload bytes",
        }[corruption]
    with pytest.raises(RuntimeError, match=message):
        TieredQIndex.load(str(path))


@pytest.mark.parametrize("mode", ["full", "fast"])
def test_native_and_exact_indexes_do_not_warn(tmp_path, mode):
    import warnings

    vectors = np.random.default_rng(61).normal(size=(32, 8)).astype(np.float32)
    index = TieredQIndex(dimensions=8, code_bits=16, mode=mode)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index.add(vectors)
        if index.uses_scalar_fast_scan:
            pytest.skip("CPU has no native fast kernel")
        path = str(tmp_path / "native.tq")
        index.save(path)
        loaded = TieredQIndex.load(path)
        assert not loaded.uses_scalar_fast_scan
        loaded.search(vectors[:1])
    assert not caught


def test_fast_recall_rises_monotonically_with_code_bits():
    """Regression (#89): fast-mode recall@10 rises monotonically across the 512-bit / 3-bit tier boundary."""
    d, n, qn, k = 200, 10_000, 128, 10
    rng = np.random.default_rng(89)
    decay = (1.0 - 0.001 * np.arange(d, dtype=np.float32))[None, :]
    base = rng.normal(size=(n, d)).astype(np.float32) * decay
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    anchors = base[(np.arange(qn) * 73) % n]
    queries = (anchors + np.float32(0.85 / np.sqrt(d)) * rng.normal(size=(qn, d)).astype(np.float32)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    truth = np.argpartition(-(queries @ base.T), k, axis=1)[:, :k]

    def recall_at_k(ids):
        return sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids, truth)) / (qn * k)

    budgets = (200, 400, 520, 600, 700, 800)
    recalls = []
    for code_bits in budgets:
        fast = TieredQIndex(dimensions=d, code_bits=code_bits, metric="cosine", mode="fast")
        fast.add(base)
        _, f_ids = fast.search(queries, k=k)
        r_fast = recall_at_k(f_ids)
        recalls.append(r_fast)
        if code_bits == 600:
            full = TieredQIndex(dimensions=d, code_bits=code_bits, metric="cosine", mode="full")
            full.add(base)
            _, e_ids = full.search(queries, k=k)
            assert r_fast >= recall_at_k(e_ids) - 0.02

    for prev_b, curr_b, prev_r, curr_r in zip(budgets, budgets[1:], recalls, recalls[1:]):
        assert curr_r > prev_r, f"recall@10 regressed from {prev_b}b ({prev_r:.4f}) to {curr_b}b ({curr_r:.4f})"
