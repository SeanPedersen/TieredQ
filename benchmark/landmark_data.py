"""VIBE Landmark-Nomic-768: all 760,757 unit-normalized base rows and the supplied 1,000 queries.

Truth is recomputed like every other set's and must agree with the neighbors shipped in the file.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

BASE_ROWS = 760_757
DIMENSIONS = 768
QUERY_COUNT = 1000


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def prepare_landmark(root, max_base=None, query_count=QUERY_COUNT):
    import h5py
    from data import MIN_TRUTH_OVERLAP, SOURCES, TOP_K, download, ground_truth, normalize
    root = Path(root)
    n = min(max_base or BASE_ROWS, BASE_ROWS)
    if n < TOP_K or not 1 <= query_count <= QUERY_COUNT:
        raise ValueError("Need at least 10 base rows and 1–1000 queries")
    cache = root / f"landmark-{n}-{query_count}-v1.npz"
    if cache.exists():
        with np.load(cache) as arrays:
            return arrays["base"], arrays["queries"], arrays["truth"]
    source = SOURCES["landmark"]
    path = root / "landmark-nomic-768-normalized.hdf5"
    download(source["url"], path, source["sha256"])
    with h5py.File(path) as handle:
        if handle["train"].shape != (BASE_ROWS, DIMENSIONS) or handle["test"].shape != (QUERY_COUNT, DIMENSIONS):
            raise ValueError(f"Unexpected Landmark shapes {handle['train'].shape}, {handle['test'].shape}")
        base = normalize(handle["train"][:n])
        queries = normalize(handle["test"][:query_count])
        supplied = handle["neighbors"][:query_count, :TOP_K]
    print(f"Exact FP32 truth: landmark {base.shape}, queries={len(queries)}", flush=True)
    truth = ground_truth(base, queries, False)
    overlap = None
    if n == BASE_ROWS:
        overlap = float(np.mean([len(set(a) & set(b)) / TOP_K for a, b in zip(truth, supplied, strict=True)]))
        if overlap < MIN_TRUTH_OVERLAP:
            raise ValueError(f"Recomputed truth overlaps the supplied neighbors by only {overlap:.4f}")
    np.savez(cache, base=base, queries=queries, truth=truth)
    manifest = dict(source=source, dataset="landmark", base_n=n, queries=query_count,
                    supplied_neighbor_overlap=overlap, base_sha256=digest(base), queries_sha256=digest(queries),
                    truth_sha256=digest(truth))
    cache.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return base, queries, truth
