"""#55 option A prototype: HyperHull routing (coarse → fine cells → 2-bit sketch → 4-bit suffix → graph) with TieredQ
codes as the final scoring tier instead of the FP16 vectors (`HullRouter.attach_tieredq`).

Per dataset: build the bench_fair HyperHull router once, then for each TieredQ budget (bits/dim) attach the codes and
sweep the bench_fair `scale`-tag configs with the final rerank width V (and expand_exact) widened ×1/×2/×4/×8.
Reports R@10 and pinned 1-thr µs per config, the best µs at R ≥ .85/.90/.95, and the modelled RAM per row with the
FP16 store dropped: 40 B pass 1 + 96 B suffix + 4·graph_k B graph + 8 B id + TieredQ bytes.
Usage: uv run python experiments/tq_hull/tq_final.py sift|glove|dbpedia [--n 100000] [--bits 1.5,2,3,4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import ctypes

import numpy as np

OMP_THREADS = ctypes.CDLL("libgomp.so.1").omp_set_num_threads  # TieredQ query prep forks OpenMP teams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native"))
from bench_fair import BENCH_CORE, CACHE_DIR, GRAPH_K, K, load_for_method, recall  # noqa: E402
from profile_stages import build  # noqa: E402

TARGETS = (0.85, 0.90, 0.95)
SKETCH_BYTES, SUFFIX_BYTES, ID_BYTES = 40, 96, 8


def sweep(router, q, gt, configs, widen=(1, 2, 4, 8)) -> list[dict]:
    pts = []
    for p in configs:
        for w in widen:
            pp = dict(p, rerank=p["rerank"] * w, expand_exact=p.get("expand_exact", 0) * w)
            pp["refine"] = max(pp.get("refine", 0), pp["rerank"])
            best = None
            for _ in range(2):
                t0 = time.perf_counter()
                _, ids, _ = router.search(q, K, n_threads=1, **pp)
                us = (time.perf_counter() - t0) / len(q) * 1e6
                best = us if best is None else min(best, us)
            pts.append(dict(p=pp, r=float(recall(ids, gt)), us=best))
    return pts


def frontier(pts) -> str:
    cells = []
    for t in TARGETS:
        ok = [x for x in pts if x["r"] >= t]
        cells.append(f"R{t:.2f}: {min(ok, key=lambda x: x['us'])['us']:.0f}" if ok else f"R{t:.2f}: N/R")
    return f"max R {max(x['r'] for x in pts):.4f} | " + "  ".join(cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--bits", default="1.5,2,3,4")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    tag_n = f"{args.n // 1000}k"
    path = next(CACHE_DIR / f"fair_{args.dataset}_{tag_n}_hyperhull{t}.json" for t in ("_scale", "_vsfaiss", "")
                if (CACHE_DIR / f"fair_{args.dataset}_{tag_n}_hyperhull{t}.json").exists())
    cache = json.loads(path.read_text())
    configs = [b["p"] for b in cache["targets"].values()]

    router, _, q, gt = build(args.dataset, args.n, args.threads)
    base, _, _, _ = load_for_method(args.dataset, "hyperhull", args.n)  # router input (fp16, GloVe padded)
    stored = np.asarray(router.stored_ids(), dtype=np.int64)
    rows = np.ascontiguousarray(base[stored], dtype=np.float32)
    del base
    dim = rows.shape[1]
    every_core = os.sched_getaffinity(0)
    fp16_row = dim * 2 + SKETCH_BYTES + SUFFIX_BYTES + 4 * GRAPH_K + ID_BYTES

    os.sched_setaffinity(0, {BENCH_CORE}); OMP_THREADS(1)
    print(f"{args.dataset} {tag_n} dim {dim}: FP16 exact   {fp16_row:5d} B/row | {frontier(sweep(router, q, gt, configs, (1, 2)))}",
          flush=True)
    os.sched_setaffinity(0, every_core); OMP_THREADS(args.threads)
    for bits in map(float, args.bits.split(",")):
        t0 = time.perf_counter()
        bpv = router.attach_tieredq(rows, int(round(bits * dim)))
        enc_s = time.perf_counter() - t0
        os.sched_setaffinity(0, {BENCH_CORE}); OMP_THREADS(1)
        pts = sweep(router, q, gt, configs)
        os.sched_setaffinity(0, every_core); OMP_THREADS(args.threads)
        row = bpv + SKETCH_BYTES + SUFFIX_BYTES + 4 * GRAPH_K + ID_BYTES
        print(f"  TQ {bits:g} b/dim ({bpv} B, train+encode {enc_s:.1f} s) {row:5d} B/row | {frontier(pts)}", flush=True)
    router.detach_tieredq()


if __name__ == "__main__":
    main()
