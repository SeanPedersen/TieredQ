"""Low-noise per-row cost of the graph self-search (GH #67): build without graph once, then time single-thread
search() of strided base rows with the graph-build params, pinned to one core (min of repeats), plus a hash of the
returned ids so exact (output-preserving) optimizations can be verified.

Usage: uv run python experiments/native/selfsearch_bench.py glove|dbpedia|sift [--n 0] [--rows 20000] [--core 2]
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_fair import load_for_method  # noqa: E402

FULL_GRAPH = dict(shortlist=48, fine_cells=96, rerank=32, refine=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("dbpedia", "sift", "glove"))
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--rows", type=int, default=20_000)
    ap.add_argument("--core", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    from hyperhull_native import build_router

    base, _, _, cfg = load_for_method(args.dataset, "hyperhull", args.n)
    base = np.ascontiguousarray(base)
    router, _ = build_router(base, coarse_lists=cfg["nlist"] if args.n else 1024, fine_per_coarse=32,
                             pca_dims=cfg["pca_dims"], coarse_dims=64, graph_k=0, n_threads=8)
    ids = router.stored_ids()
    rows = ids[:: max(1, len(ids) // args.rows)][: args.rows]
    queries = np.ascontiguousarray(base[rows], dtype=np.float32)
    params = FULL_GRAPH if args.n == 0 else dict(shortlist=cfg["graph_shortlist"], fine_cells=cfg["graph_fine_cells"],
                                                 rerank=cfg["graph_rerank"], refine=cfg["graph_refine"])
    os.sched_setaffinity(0, {args.core})
    best = float("inf")
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        _, found, stats = router.search(queries, 17, n_threads=1, **params)
        best = min(best, time.perf_counter() - t0)
    digest = hashlib.sha1(found.tobytes()).hexdigest()[:12]
    stages = stats[:, 3:10].mean(0) / 1e3
    names = "project coarse fine sketch refine rerank expand".split()
    print(f"{args.dataset} n={len(base)} rows={len(rows)} {best / len(rows) * 1e6:.2f} us/row ids={digest} | "
          + " ".join(f"{n}={u:.1f}" for n, u in zip(names, stages)), flush=True)


if __name__ == "__main__":
    main()
