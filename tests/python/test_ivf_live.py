"""TieredQIVFIndex as an application store: caller ids, deletion and allow lists, kept by save and load."""

import pickle
import signal
import subprocess
import sys

import numpy as np
import pytest

from tieredq import IVFGraphIndex, TieredQIndex, TieredQIVFIndex

DIMENSIONS = 24
ROWS = 800
K = 5
VECTORS = np.random.default_rng(1).standard_normal((ROWS, DIMENSIONS)).astype(np.float32)
QUERIES = VECTORS[:20] + 0.01
IDS = np.random.default_rng(2).permutation(ROWS).astype(np.uint64) + (1 << 40)


@pytest.fixture
def index():
    index = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=16)
    index.build(VECTORS, ids=IDS)
    return index


def test_ids_remove_and_reload(index, tmp_path):
    scores, ids = index.search(QUERIES, k=K, nprobe=16)
    assert ids.dtype == np.uint64
    np.testing.assert_array_equal(ids[:, 0], IDS[:20])
    assert int(IDS[0]) in index and 3 not in index
    assert index.remove(int(IDS[0])) is True and index.remove(int(IDS[0])) is False
    assert index.remove(np.append(IDS[:10], np.uint64(3))) == 9
    assert len(index) == ROWS - 10
    np.testing.assert_array_equal(index.contains(IDS[:12]), [False] * 10 + [True] * 2)
    expected = index.search(QUERIES, k=K, nprobe=16)
    assert not np.isin(expected[1], IDS[:10]).any()
    index.save(tmp_path / "live.tq")
    loaded = TieredQIVFIndex.load(tmp_path / "live.tq")
    assert len(loaded) == ROWS - 10 and int(IDS[0]) not in loaded
    for actual, wanted in zip(loaded.search(QUERIES, k=K, nprobe=16), expected):
        np.testing.assert_array_equal(actual, wanted)


def test_allowlist(index):
    allowed = IDS[100:140]
    scores, ids = index.search(QUERIES, k=K, nprobe=1, allowlist=allowed)
    assert ids.shape == (20, K) and np.isin(ids, allowed).all() and np.isfinite(scores).all()
    exact = np.argsort(((QUERIES[:, None] - VECTORS[None, 100:140]) ** 2).sum(-1), axis=1)[:, :K]
    full = index.search(QUERIES, k=K, nprobe=16, allowlist=allowed)[1]
    assert np.mean([len(set(a) & set(b)) / K for a, b in zip(full, allowed[exact])]) > 0.85
    prepared = index.prepare_filter(allowed)
    assert len(prepared) == 40
    np.testing.assert_array_equal(index.search(QUERIES, k=K, nprobe=16, allowlist=prepared)[1], full)
    assert index.search(QUERIES[0], k=K, nprobe=1, allowlist=IDS[:2])[1].shape == (2,)
    with pytest.raises(KeyError):
        index.search(QUERIES, k=K, nprobe=1, allowlist=np.array([7], np.uint64))
    with pytest.raises(ValueError):
        index.search(QUERIES, k=K, nprobe=1, allowlist=np.array([], np.uint64))
    index.remove(int(IDS[100]))
    with pytest.raises(ValueError, match="filter"):
        index.search(QUERIES, k=K, nprobe=1, allowlist=prepared)


def test_build_rejects_bad_ids(index):
    before = index.to_bytes()
    with pytest.raises(ValueError, match="repeated"):
        index.build(VECTORS, ids=np.zeros(ROWS, np.uint64))
    with pytest.raises(ValueError, match="one value per row"):
        index.build(VECTORS, ids=IDS[:-1])
    assert index.to_bytes() == before


@pytest.mark.parametrize("options", [{}, {"store_refine": False}, {"manifolds": 2}])
def test_add(options, tmp_path):
    index = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=16, **options)
    index.add(VECTORS[:600])
    index.add_with_ids(VECTORS[600:700], IDS[600:700])
    index.add(VECTORS[700:])
    assert len(index) == ROWS
    first_automatic = int(IDS[600:700].max()) + 1
    expected = np.concatenate([np.arange(600), IDS[600:700], first_automatic + np.arange(100)]).astype(np.uint64)
    _, ids = index.search(VECTORS, k=1, nprobe=16)
    assert np.mean(ids[:, 0] == expected) > 0.98
    index.remove(expected[650:750])
    index.save(tmp_path / "grown.tq")
    loaded = TieredQIVFIndex.load(tmp_path / "grown.tq")
    if "store_refine" in options:
        loaded.write_refine(tmp_path / "tier.rows", VECTORS[:600])
        loaded.attach_refine(tmp_path / "tier.rows")
    for actual, wanted in zip(loaded.search(QUERIES, k=K, nprobe=4), index.search(QUERIES, k=K, nprobe=4)):
        np.testing.assert_array_equal(actual, wanted)
    before = index.to_bytes()
    for ids in (expected[:2], np.array([5000, 5000], np.uint64), np.array([5000], np.uint64)):
        with pytest.raises(ValueError):
            index.add_with_ids(VECTORS[:2], ids)
    assert index.to_bytes() == before
    if "store_refine" in options:
        tier = tmp_path / "tier.rows"  # the file the attached tier reads
        assert loaded.compact(refine_path=tier) is None
        assert loaded.refine_path == str(tier) and not list(tmp_path.glob("*.partial"))
    else:
        loaded.compact()
    assert len(loaded) == ROWS - 100 and loaded.storage_bytes < index.storage_bytes
    for actual, wanted in zip(loaded.search(QUERIES, k=K, nprobe=16), index.search(QUERIES, k=K, nprobe=16)):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("options", [{}, {"mode": "full"}, {"manifolds": 2}])
def test_flat_index(options, tmp_path):
    index = TieredQIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", **options)
    with pytest.raises(ValueError):
        index.add_with_ids(VECTORS[:2], np.array([3, 3], np.uint64))
    index.add_with_ids(VECTORS[:700], IDS[:700])
    index.add(VECTORS[700:])
    expected = np.concatenate([IDS[:700], IDS[:700].max() + 1 + np.arange(100, dtype=np.uint64)])
    assert np.mean(index.search(VECTORS, k=1)[1][:, 0] == expected) > 0.98
    assert index.remove(expected[:50]) == 50 and int(expected[0]) not in index and len(index) == ROWS - 50
    np.testing.assert_array_equal(index.contains(expected[49:51]), [False, True])
    results = index.search(QUERIES, k=K)
    assert results[1].dtype == np.uint64 and not np.isin(results[1], expected[:50]).any()
    allowed = expected[100:103]
    _, ids = index.search(QUERIES, k=K, allowlist=allowed)
    np.testing.assert_array_equal(np.sort(ids, axis=1), np.tile(np.sort(allowed), (20, 1)))
    np.testing.assert_array_equal(index.search(QUERIES, k=K, allowlist=index.prepare_filter(allowed))[1], ids)
    with pytest.raises(KeyError):
        index.search(QUERIES, k=K, allowlist=expected[:1])
    with pytest.raises(ValueError):
        index.search(QUERIES, k=K, allowlist=np.array([], np.uint64))
    index.save(str(tmp_path / "flat.tq"))
    loaded = TieredQIndex.load(str(tmp_path / "flat.tq"))
    for _ in range(2):
        assert len(loaded) == ROWS - 50
        for actual, wanted in zip(loaded.search(QUERIES, k=K), results):
            np.testing.assert_array_equal(actual, wanted)
        loaded.compact()


@pytest.mark.parametrize("options", [{}, {"graph_k": 0}, {"final": "fp16"}, {"final": "tieredq", "final_code_bits": 4 * DIMENSIONS}])
def test_graph_index(options, tmp_path):
    index = IVFGraphIndex.build(VECTORS[:600], **options)
    index.add_with_ids(VECTORS[600:700], IDS[600:700] + (1 << 40))
    index.add(VECTORS[700:])
    named = IDS[600:700] + (1 << 40)
    expected = np.concatenate([np.arange(600, dtype=np.uint64), named, named.max() + 1 + np.arange(100, dtype=np.uint64)])
    assert index.added_rows == 200
    assert np.mean(index.search(VECTORS, k=1, effort=4.0)[1][:, 0] == expected) > 0.95
    with pytest.raises(ValueError):
        index.add_with_ids(VECTORS[:1], expected[:1])
    dropped = expected[[0, 1, 2, 650, 750]]
    assert index.remove(dropped) == 5 and int(dropped[3]) not in index and len(index) == ROWS - 5
    results = index.search(QUERIES, k=K)
    assert results[1].dtype == np.uint64 and not np.isin(results[1], dropped).any()
    allowed = expected[[100, 640, 790]]
    _, ids = index.search(QUERIES, k=K, allowlist=allowed)
    np.testing.assert_array_equal(np.sort(ids, axis=1), np.tile(np.sort(allowed), (20, 1)))
    np.testing.assert_array_equal(index.search(QUERIES, k=K, allowlist=index.prepare_filter(allowed))[1], ids)
    with pytest.raises(KeyError):
        index.search(QUERIES, k=K, allowlist=dropped)
    with pytest.raises(ValueError):
        index.search(QUERIES, k=K, allowlist=np.array([], np.uint64))
    index.save(str(tmp_path / "graph.tq"))
    loaded = IVFGraphIndex.load(str(tmp_path / "graph.tq"))
    for actual, wanted in zip(loaded.search(QUERIES, k=K), results):
        np.testing.assert_array_equal(actual, wanted)
    kept = ~np.isin(expected, dropped)
    loaded.compact()
    assert loaded.added_rows == 0 and len(loaded) == ROWS - 5
    assert np.mean(loaded.search(VECTORS[kept], k=1, effort=4.0)[1][:, 0] == expected[kept]) > 0.95


@pytest.mark.parametrize("options", [{"manifolds": 1}, {"manifolds": 2}, {"manifolds": 1, "refine_rows": "prefix_and_suffix"}])
def test_tier_file_belongs_to_its_index(options, tmp_path):
    index = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=16, refine_path=tmp_path / "a.rows", **options)
    index.build(VECTORS[:700])
    index.attach_refine(tmp_path / "a.rows", queue_depth=2)
    built_bits = index.scan_bits
    index.add(VECTORS[700:])
    assert abs(index.scan_bits - built_bits) <= 1
    index.remove(np.arange(20, dtype=np.uint64))
    index.attach_refine(tmp_path / "a.rows")  # rows added or deleted since leave the pair valid
    results = index.search(QUERIES, k=K, nprobe=16)
    with pytest.raises(RuntimeError, match="written for another"):
        index.attach_refine(tmp_path / "a.rows", order="input")
    (tmp_path / "db").mkdir()
    index.save(tmp_path / "db/index.tq")

    def assert_loads(**arguments):
        loaded = TieredQIVFIndex.load(tmp_path / "db/index.tq", **arguments)
        for actual, wanted in zip(loaded.search(QUERIES, k=K, nprobe=16), results):
            np.testing.assert_array_equal(actual, wanted)

    assert_loads()
    (tmp_path / "a.rows").rename(tmp_path / "b.rows")
    missing = TieredQIVFIndex.load(tmp_path / "db/index.tq")
    assert not missing.has_refine_rows and missing.refine_path == str(tmp_path / "a.rows")
    with pytest.raises(RuntimeError, match="a.rows"):
        missing.search(QUERIES, k=K, nprobe=16)
    assert_loads(refine_path=tmp_path / "b.rows")
    (tmp_path / "b.rows").rename(tmp_path / "db/a.rows")
    assert_loads()  # found next to the index

    index.compact(refine_path=tmp_path / "db/a.rows")
    with pytest.raises(RuntimeError, match="does not match the index"):
        TieredQIVFIndex.load(tmp_path / "db/index.tq")
    # The same shape and lists, one vector replaced: only the stored codes tell the two apart.
    last = len(VECTORS) - 1
    index.remove(last)
    index.add_with_ids(VECTORS[last:] + np.float32(1e-2), np.array([last], np.uint64))
    index.compact(refine_path=tmp_path / "c.rows")
    with pytest.raises(RuntimeError, match="written for another"):
        index.attach_refine(tmp_path / "db/a.rows")
    index.save(tmp_path / "db/index.tq")
    assert TieredQIVFIndex.load(tmp_path / "db/index.tq").refine_path == str(tmp_path / "c.rows")


@pytest.mark.parametrize("first", ["build", "add"])
def test_refine_path_needs_no_other_call(first, tmp_path):
    path = tmp_path / "refine.rows"
    index = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=16, refine_path=path)
    getattr(index, first)(VECTORS[:700])
    assert index.refine_path == str(path)
    index.add(VECTORS[700:])
    index.save(tmp_path / "index.tq")
    results = index.search(QUERIES, k=K, nprobe=16)

    index.compact()
    assert index.refine_path == str(tmp_path / "refine.1.rows")
    loaded = TieredQIVFIndex.load(tmp_path / "index.tq")  # its file is still there
    for same in (index, loaded):
        for actual, wanted in zip(same.search(QUERIES, k=K, nprobe=16), results):
            np.testing.assert_array_equal(actual, wanted)
    loaded.build(VECTORS)
    assert loaded.refine_path == str(tmp_path / "refine.2.rows") and len(loaded.search(QUERIES, k=K, nprobe=16)[1])
    loaded.remove(np.arange(ROWS, dtype=np.uint64))
    loaded.compact()
    loaded.add(VECTORS)
    assert loaded.refine_path == str(tmp_path / "refine.3.rows")
    assert loaded.search(VECTORS[:1], k=1, nprobe=16)[1][0, 0] == ROWS


def test_bytes_and_pickle(tmp_path):
    flat = TieredQIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2")
    ivf = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=16)
    stored = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=16, refine_path=tmp_path / "refine.rows")
    graph = IVFGraphIndex.build(VECTORS[:700], coarse_lists=4)
    for index, options in ((flat, {}), (ivf, {"nprobe": 16}), (stored, {"nprobe": 16}), (graph, {})):
        index.add_with_ids(VECTORS[700:], IDS[700:])
        index.remove(IDS[700:710])
        results = index.search(QUERIES, k=K, **options)
        for copy in (type(index).from_bytes(index.to_bytes()), pickle.loads(pickle.dumps(index))):
            assert len(copy) == len(index) and copy.to_bytes() == index.to_bytes()
            for actual, wanted in zip(copy.search(QUERIES, k=K, **options), results):
                np.testing.assert_array_equal(actual, wanted)
        damaged = bytearray(index.to_bytes())
        with pytest.raises(RuntimeError):
            type(index).from_bytes(bytes(damaged[: len(damaged) // 2]))
        index.save(tmp_path / "index.tq")
        assert (tmp_path / "index.tq").read_bytes() == index.to_bytes()
        damaged[len(damaged) // 2] ^= 1
        with pytest.raises(RuntimeError, match="checksum"):
            type(index).from_bytes(bytes(damaged))


def test_drift(tmp_path):
    rng = np.random.default_rng(5)  # enough rows that the models do not overfit the built ones
    rows = (rng.normal(size=(6000, DIMENSIONS)) * np.exp(-np.arange(DIMENSIONS) / 8)).astype(np.float32)
    same, moved = rows[4000:], rows[4000:] + 4 * rng.normal(size=DIMENSIONS).astype(np.float32)
    build = dict(metric="l2", lists=8)
    for make in (lambda: TieredQIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2"),
                 lambda: TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, **build),
                 lambda: TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, metric="l2", lists=0),
                 lambda: TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, manifolds=2, **build), None):
        def built():
            if make is None:
                return IVFGraphIndex.build(rows[:4000], coarse_lists=4)
            index = make()
            index.add(rows[:4000])
            return index

        index = built()
        flat = isinstance(index, TieredQIndex)
        fresh = index.drift()
        assert fresh["pending_share"] == fresh["deleted_share"] == fresh["grown_share"] == 0
        assert fresh["distance_ratio"] == 1 and (fresh["imbalance"] == 0 if flat else fresh["imbalance"] >= 1)
        assert fresh["imbalance"] == pytest.approx(fresh["built_imbalance"])
        index.save(tmp_path / "index.tq")
        index = type(index).load(tmp_path / "index.tq")
        index.add(same)
        index.remove(np.arange(600, dtype=np.uint64))
        drift = index.drift()
        assert drift["grown_share"] == 0.5 and drift["deleted_share"] == pytest.approx(0.1)
        assert drift["pending_share"] == (0 if flat else pytest.approx(1 / 3))
        assert 0.7 < drift["distance_ratio"] < 1.5
        index.compact()
        assert index.drift()["pending_share"] == index.drift()["deleted_share"] == 0
        assert index.drift()["distance_ratio"] == drift["distance_ratio"]
        shifted = built()
        shifted.add(moved)
        assert shifted.drift()["distance_ratio"] > 1.5 * drift["distance_ratio"]


SAVE_UNTIL_LIMIT = """
import resource, signal, sys, tieredq
kind, source, target, limit, killed = sys.argv[1:]
index = getattr(tieredq, kind).load(source)
signal.signal(signal.SIGXFSZ, signal.SIG_DFL if killed == "True" else signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (int(limit), int(limit)))
index.save(target)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs a file size limit")
@pytest.mark.parametrize("killed", [False, True])
@pytest.mark.parametrize("kind", ["IVFGraphIndex", "TieredQIVFIndex", "TieredQIndex"])
def test_interrupted_save_keeps_the_old_file(kind, killed, tmp_path):
    if kind == "IVFGraphIndex":
        index = IVFGraphIndex.build(VECTORS)
    else:
        index = {"TieredQIVFIndex": TieredQIVFIndex, "TieredQIndex": TieredQIndex}[kind](DIMENSIONS, 4 * DIMENSIONS)
        index.add(VECTORS)
    target, changed = tmp_path / "index.tq", tmp_path / "changed.tq"
    index.save(target)
    before = target.read_bytes()
    index.remove(0)
    index.save(changed)
    arguments = [kind, changed, target, changed.stat().st_size // 2, killed]
    run = subprocess.run([sys.executable, "-c", SAVE_UNTIL_LIMIT, *map(str, arguments)], capture_output=True, text=True)
    assert run.returncode == (-signal.SIGXFSZ if killed else 1), run.stderr
    assert target.read_bytes() == before and 0 in type(index).load(target)
    if not killed:
        assert {path.name for path in tmp_path.iterdir()} == {"index.tq", "changed.tq"}


@pytest.mark.parametrize("make", [
    lambda: IVFGraphIndex.build(VECTORS[:600]),
    lambda: TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, lists=16),
    lambda: TieredQIndex(DIMENSIONS, 4 * DIMENSIONS),
])
def test_ids_from_any_integers(make):
    index = make()
    if not isinstance(index, IVFGraphIndex):
        index.add(VECTORS[:600])
    options = {"nprobe": 16} if isinstance(index, TieredQIVFIndex) else {}
    allowed = list(range(20, 60))
    wanted = index.search(QUERIES, k=K, allowlist=np.array(allowed, np.uint64), **options)[1]
    for ids in (allowed, tuple(allowed), set(allowed), range(20, 60), np.array(allowed), index.prepare_filter(allowed)):
        np.testing.assert_array_equal(index.search(QUERIES, k=K, allowlist=ids, **options)[1], wanted)
    index.add_with_ids(VECTORS[600:602], [2**64 - 2, 700])
    assert index.contains([700, 2**64 - 2, 701]).tolist() == [True, True, False]
    assert index.remove([700, 701]) == 1 and index.remove([]) == 0
    for call in (index.contains, index.remove, index.prepare_filter):
        for floats in ([1.0], np.array([1.5])):
            with pytest.raises(TypeError):
                call(floats)
        for negative in ([-1], np.array([-1])):
            with pytest.raises((ValueError, OverflowError)):
                call(negative)


def test_build_takes_a_list_of_ids():
    index = TieredQIVFIndex(DIMENSIONS, 4 * DIMENSIONS, lists=16)
    index.build(VECTORS[:300], ids=list(range(50, 350)))
    assert 50 in index and 349 in index and 0 not in index


@pytest.mark.parametrize("options, nprobe", [
    ({"lists": 64}, 8), ({"lists": 64, "manifolds": 2}, 8), ({"lists": 64, "refine_path": "refine"}, 8), ({}, 16),
])
def test_filters_keep_recall(options, nprobe, tmp_path):
    random = np.random.default_rng(4)
    spread = np.exp(-np.arange(DIMENSIONS) / 6)
    centres = random.standard_normal((40, DIMENSIONS)) * spread * 2
    rows = (centres[random.integers(40, size=8000)] + random.standard_normal((8000, DIMENSIONS)) * spread).astype(np.float32)
    queries = rows[:200] + 0.01
    options = {key: tmp_path / value if key == "refine_path" else value for key, value in options.items()}
    index = TieredQIVFIndex(DIMENSIONS, 6 * DIMENSIONS, metric="l2", **options)
    index.build(rows)
    distances = ((queries[:, None] - rows[None]) ** 2).sum(2)

    def recall(allowed):
        truth = allowed[np.argpartition(distances[:, allowed], 10, axis=1)[:, :10]]
        found = index.search(queries, k=10, nprobe=nprobe, allowlist=None if len(allowed) == len(rows) else allowed)[1]
        return np.mean([np.isin(ids, best).mean() for ids, best in zip(found, truth)])

    unfiltered = recall(np.arange(len(rows)))
    along = np.argsort(rows[:, 0])
    for allowed in (along[:800], along[-800:], along[:4000], random.permutation(8000)[:240]):
        assert recall(allowed) > unfiltered - 0.04
