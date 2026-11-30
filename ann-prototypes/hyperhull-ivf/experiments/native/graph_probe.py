"""Fast k-NN graph probe for build_router (GH #67): build stats + graph recall@k on sampled rows vs exact k-NN.

Each config runs in the same process after one dataset load (graph-mode / parameter sweeps, not RAM numbers;
use bench_fair.py for process-isolated build RAM and the query frontier).

Usage:
  uv run python experiments/native/graph_probe.py dbpedia|sift|glove [--n 100000] [--threads 8]
      '{"graph_cells": false}' '{"graph_pool_cells": 32}' ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_fair import CACHE_DIR, GRAPH_K, load_for_method, proc_mem_mb  # noqa: E402

SAMPLE_ROWS = 2000


def exact_knn(dataset: str, base: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """Exact GRAPH_K nearest original ids (self excluded) of the sampled original rows, cached."""
    path = CACHE_DIR / f"graph_gt_{dataset}_{len(base)}_{len(sample)}.npy"
    if path.exists():
        return np.load(path)
    import faiss

    xb = np.ascontiguousarray(base, dtype=np.float32)
    index = faiss.IndexFlatL2(xb.shape[1])
    index.add(xb)
    _, ids = index.search(xb[sample], GRAPH_K + 1)
    gt = np.array([[j for j in row if j != s][:GRAPH_K] for s, row in zip(sample, ids)], dtype=np.int64)
    np.save(path, gt)
    return gt


def graph_recall(router, sample: np.ndarray, gt: np.ndarray) -> float:
    ids = router.stored_ids()
    row_of = np.empty_like(ids)
    row_of[ids] = np.arange(len(ids))
    graph = router.graph()
    found = ids[graph[row_of[sample]]]
    return float(np.mean([len(set(f) & set(g)) / GRAPH_K for f, g in zip(found, gt)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("dbpedia", "sift", "glove"))
    ap.add_argument("configs", nargs="*", default=["{}"], help="JSON build_router overrides, one build each")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    from hyperhull_native import build_router

    base, _, _, cfg = load_for_method(args.dataset, "hyperhull", args.n)
    base = np.ascontiguousarray(base)
    sample = np.random.default_rng(0).choice(len(base), SAMPLE_ROWS, replace=False)
    gt = exact_knn(args.dataset, base, sample)
    defaults = dict(
        coarse_lists=cfg["nlist"], fine_per_coarse=cfg["fine_per_coarse"], pca_dims=cfg["pca_dims"],
        coarse_dims=cfg["coarse_dims"], gamma=0.5, graph_k=GRAPH_K, graph_shortlist=cfg["graph_shortlist"],
        graph_fine_cells=cfg["graph_fine_cells"], graph_rerank=cfg["graph_rerank"], graph_refine=cfg["graph_refine"],
        seed=42, n_threads=args.threads,
    )
    for text in args.configs:
        overrides = json.loads(text)
        t0 = time.perf_counter()
        router, st = build_router(base, **(defaults | overrides))
        wall = time.perf_counter() - t0
        rec = graph_recall(router, sample, gt)
        stages = " ".join(f"{k[:-2]}={v:.2f}" for k, v in st.items() if k.endswith("_s") and k != "total_s")
        print(f"{text:<60} wall={wall:6.2f}s graph_recall@{GRAPH_K}={rec:.4f} hwm={proc_mem_mb()[1]:.0f}MB | {stages}",
              flush=True)
        del router


if __name__ == "__main__":
    main()
