"""Query value of a graph build config: build_router with JSON overrides, then R@10 / pinned 1-thr µs at the
bench_fair configs of tag `scale` (the self-search graph's frontier picks), plus graph build seconds.

Each override set builds in the same process after one dataset load (compare graph stages, not peak RAM).
Usage: uv run python experiments/native/graph_query_eval.py sift|glove [--n 1000000] '{}' '{"graph_method": "leaves"}'
"""
from __future__ import annotations

import argparse
import json
import os
import time

from bench_fair import BENCH_CORE, CACHE_DIR, GRAPH_K, K, load_for_method, recall, release_heap
from hyperhull_native import build_router


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("overrides", nargs="*", default=["{}"])
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    tag_n = f"{args.n // 1000}k"
    configs = {t: b["p"] for t, b in json.loads(
        (CACHE_DIR / f"fair_{args.dataset}_{tag_n}_hyperhull_scale.json").read_text())["targets"].items()}
    base, q, gt, cfg = load_for_method(args.dataset, "hyperhull", args.n)
    every_core = os.sched_getaffinity(0)
    for text in args.overrides:
        build_args = dict(
            coarse_lists=cfg["nlist"], fine_per_coarse=cfg["fine_per_coarse"], pca_dims=cfg["pca_dims"],
            coarse_dims=cfg["coarse_dims"], gamma=0.5, beta=0.0, residual=True, bitplane=True, graph_k=GRAPH_K,
            graph_shortlist=cfg["graph_shortlist"], graph_fine_cells=cfg["graph_fine_cells"],
            graph_rerank=cfg["graph_rerank"], graph_refine=cfg["graph_refine"], graph_reverse=True, seed=42,
            n_threads=args.threads,
        )
        build_args.update(json.loads(text))
        t0 = time.perf_counter()
        router, st = build_router(base, **build_args)
        wall = time.perf_counter() - t0
        os.sched_setaffinity(0, {BENCH_CORE})
        time.sleep(1.0)
        cells = []
        for target, p in configs.items():
            best = None
            for _ in range(3):
                t1 = time.perf_counter()
                _, ids, _ = router.search(q, K, n_threads=1, **p)
                us = (time.perf_counter() - t1) / len(q) * 1e6
                best = us if best is None else min(best, us)
            cells.append(f"R{target}: {float(recall(ids, gt)):.4f}/{best:.0f}")
        os.sched_setaffinity(0, every_core)
        print(f"{text:<72} build {wall:5.1f} s graph {float(st['graph_s']):5.2f} s (cand {float(st['graph_cand_s']):5.2f}) | "
              + "  ".join(cells), flush=True)
        del router
        release_heap()


if __name__ == "__main__":
    main()
