"""GloVe-200 at 1M, retaining the original 100K base as a subset.

The seed-42 draw of data.py's 100K sample is extended by 900K of the remaining rows from the same RNG stream.
"""
from pathlib import Path
import numpy as np

BASE_ROWS = 1_000_000
SAMPLE_ROWS = 100_000
DIMENSIONS = 200
QUERY_COUNT = 1000


def build(root, cache):
    import h5py
    from data import SOURCES, SPLIT_SEED, download, ground_truth, normalize
    source = Path(root) / "glove.hdf5"
    download(SOURCES["glove"]["url"], source, SOURCES["glove"]["sha256"])
    with h5py.File(source) as handle:
        total = len(handle["train"])
        rng = np.random.default_rng(SPLIT_SEED)
        sample = np.sort(rng.choice(total, SAMPLE_ROWS, replace=False))
        remaining = np.setdiff1d(np.arange(total), sample, assume_unique=True)
        extra = rng.choice(remaining, BASE_ROWS - SAMPLE_ROWS, replace=False)
        selected = np.sort(np.concatenate([sample, extra]))
        base = normalize(np.asarray(handle["train"], dtype=np.float32)[selected])
        queries = normalize(np.asarray(handle["test"][:QUERY_COUNT], dtype=np.float32))
    print(f"Exact FP32 truth: glove1m {base.shape}, queries={len(queries)}", flush=True)
    np.savez(cache, base=base, queries=queries, truth=ground_truth(base, queries, False))


def prepare_glove1m(root, max_base=None, query_count=QUERY_COUNT):
    from data import ground_truth
    n = min(max_base or BASE_ROWS, BASE_ROWS)
    if n < 10 or not 1 <= query_count <= QUERY_COUNT:
        raise ValueError("GloVe-1M needs at least 10 base rows and 1–1000 queries")
    path = Path(root) / "glove1m-1000000-1000-v1.npz"
    if not path.is_file():
        build(root, path)
    with np.load(path) as arrays:
        base = arrays["base"]
        queries = arrays["queries"][:query_count]
        truth = arrays["truth"][:query_count]
    if base.shape != (BASE_ROWS, DIMENSIONS) or queries.shape != (query_count, DIMENSIONS):
        raise ValueError("Unexpected GloVe-1M cache dimensions")
    if n < BASE_ROWS:
        base = base[:n].copy()
        truth = ground_truth(base, queries, False)
    return base, queries, truth
