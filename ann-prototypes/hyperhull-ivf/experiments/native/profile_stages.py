"""Per-stage query time of HyperHull at a dataset size, for the configs bench_fair picked (P0 of the scaling plan).

Builds the router exactly as bench_fair's hyperhull worker does, then runs each selected config pinned to one core
and reports mean µs per stage (router QueryStats: project, coarse, fine, sketch, refine, rerank, expand) plus the
rows sketch-scored / reranked / graph-expanded per query.
Usage: uv run python experiments/native/profile_stages.py sift|glove|dbpedia [--n 1000000] [--tags scale,scale_ng]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from bench_fair import BENCH_CORE, CACHE_DIR, GRAPH_K, K, load_for_method, recall, release_heap

STAGES = ("project", "coarse", "fine", "sketch", "refine", "rerank", "expand")


def build(dataset: str, n: int, threads: int):
    from hyperhull_native import build_router

    base, q, gt, cfg = load_for_method(dataset, "hyperhull", n)
    router, st = build_router(
        base, coarse_lists=cfg["nlist"], fine_per_coarse=cfg["fine_per_coarse"], pca_dims=cfg["pca_dims"],
        coarse_dims=cfg["coarse_dims"], gamma=0.5, beta=0.0, residual=True, bitplane=True, graph_k=GRAPH_K,
        graph_shortlist=cfg["graph_shortlist"], graph_fine_cells=cfg["graph_fine_cells"],
        graph_rerank=cfg["graph_rerank"], graph_refine=cfg["graph_refine"], graph_reverse=True, seed=42,
        n_threads=threads,
    )
    del base
    release_heap()
    return router, st, q, gt


def profile(router, q, gt, p: dict, repeats: int = 3) -> dict:
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        _, ids, stats = router.search(q, K, n_threads=1, **p)
        wall = (time.perf_counter() - t0) / len(q) * 1e6
        if best is None or wall < best[0]:
            best = (wall, ids, stats)
    wall, ids, stats = best
    stage_us = stats[:, 3:].mean(0) / 1e3
    return dict(wall=wall, r=float(recall(ids, gt)), counts=stats[:, :3].mean(0), stage_us=stage_us)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--tags", default="scale,scale_ng")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    tag_n = f"{args.n // 1000}k" if args.n > 0 else "full"
    router, st, q, gt = build(args.dataset, args.n, args.threads)
    print(f"{args.dataset} {tag_n}: build stages s " + " ".join(f"{k}={float(v):.2f}" for k, v in st.items()), flush=True)

    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(1.5)
    print(f"{'config':<44} {'R@10':>6} {'wall':>6} | " + " ".join(f"{s:>7}" for s in STAGES) + " | sketched reranked expanded")
    for tag in args.tags.split(","):
        rec = json.loads((CACHE_DIR / f"fair_{args.dataset}_{tag_n}_hyperhull_{tag}.json").read_text())
        for target, b in rec["targets"].items():
            p = b["p"]
            res = profile(router, q, gt, p)
            name = f"{tag} R{target} T{p['shortlist']} F{p['fine_cells']} V{p['rerank']} R{p['refine']} H{p['hops']}"
            print(f"{name:<44} {res['r']:6.3f} {res['wall']:6.1f} | " + " ".join(f"{x:7.1f}" for x in res["stage_us"])
                  + " | " + " ".join(f"{c:8.0f}" for c in res["counts"]), flush=True)


if __name__ == "__main__":
    main()
