"""Local A/B benchmark for hyperhull-ivf on DBpedia-1536 (full 305k), SIFT-1M, or GloVe.

Uses precomputed ground truth from ~/data/ann/*_gt.npy (verified against exact L2 on a sample) to
avoid high-RAM brute-force GT computation. Reports build stage times, peak RSS, index memory,
single-thread pinned-core latency with per-stage µs breakdown, recall@10, and multi-thread QPS.

Usage:
  uv run python experiments/native/bench_local.py [--faiss] [--sweep] [--threads 8]
"""

import argparse
import gc
import itertools
import os
import resource
import time
from pathlib import Path

import numpy as np

from hyperhull_ivf.evaluate import K, recall
from hyperhull_ivf.native_router import extra_bytes, make_router, native_arrays
from hyperhull_ivf.two_stage import build_two_level_tieredq

DATA_DIR = Path.home() / "data" / "ann"
N_COARSE = 1024
FINE_PER_COARSE = 32
PCA_DIMS = 256
PREFIX_DIMS = 128
GRAPH_K = 16
GRAPH_BUILD = dict(shortlist=64, fine_cells=128, rerank=60, refine=400)
TARGETS = (0.90, 0.95, 0.99)
REPEATS = 3
BENCH_CORE = 0

# Reference frontier configs from CLAUDE.md / build_compare.py
REF_CONFIGS = (
    ("R>=0.90", dict(shortlist=16, fine_cells=50, rerank=20, refine=150, hops=1, expand_from=10, expand_exact=5)),
    ("R>=0.95", dict(shortlist=32, fine_cells=100, rerank=30, refine=200, hops=2, expand_from=20, expand_exact=10)),
    ("R>=0.99", dict(shortlist=256, fine_cells=1000, rerank=60, refine=400, hops=1, expand_from=30, expand_exact=20)),
)

# Compact sweep grid around the frontier
SWEEP_SCAN = ((16, 30), (16, 40), (16, 50), (24, 60), (32, 75), (32, 100), (48, 120), (64, 180),
              (128, 350), (192, 550), (256, 650), (256, 750), (256, 850), (256, 1000))
SWEEP_RR = ((12, 0), (16, 0), (20, 0), (30, 0), (40, 0), (50, 0), (60, 0))
SWEEP_HOPS = ((1, 10, 5), (1, 16, 8), (1, 20, 10), (2, 16, 8), (2, 20, 10), (1, 30, 15), (1, 30, 20), (2, 30, 15))


def load_dbpedia_test(n_queries: int = 1000):
    base_f16 = np.load(DATA_DIR / "dbp_base.npy", mmap_mode="r")
    queries = np.fromfile(DATA_DIR / "dbp_q.f32", dtype=np.float32).reshape(-1, base_f16.shape[1])
    gt_all = np.load(DATA_DIR / "dbp_gt.npy", mmap_mode="r")
    q_test = np.ascontiguousarray(queries[n_queries // 2 : n_queries], dtype=np.float32)
    gt_test = np.ascontiguousarray(gt_all[n_queries // 2 : n_queries, :K], dtype=np.int64)
    return base_f16, q_test, gt_test


def timed_search(router, queries, params: dict, n_threads: int, repeats: int = REPEATS):
    best_s = float("inf")
    best_out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = router.search(queries, K, n_threads=n_threads, expand_k=GRAPH_K, **params)
        dt = time.perf_counter() - t0
        if dt < best_s:
            best_s = dt
            best_out = out
    return best_s, best_out


def format_stages(stats: np.ndarray) -> str:
    # stats cols: sketched, reranked, expanded, project, coarse, fine, sketch, refine, rerank, expand (ns)
    us = stats[:, 3:10].mean(0) / 1e3
    names = ("proj", "crs", "fine", "skt", "ref", "rrk", "exp")
    return " ".join(f"{n}={v:.1f}" for n, v in zip(names, us))


def run_faiss_baseline(base_f32: np.ndarray, queries: np.ndarray, gt: np.ndarray, threads: int):
    import faiss

    faiss.omp_set_num_threads(threads)
    t0 = time.perf_counter()
    index = faiss.index_factory(base_f32.shape[1], f"IVF{N_COARSE},PQ192x4fs,Refine(Flat)")
    index.train(base_f32)
    index.add(base_f32)
    build_s = time.perf_counter() - t0
    print(f"\n[FAISS IVF1024,PQ192x4fs,Refine(Flat)] build={build_s:.2f}s ({threads} thr)", flush=True)

    faiss.omp_set_num_threads(1)
    refine = faiss.downcast_index(index)
    space = faiss.ParameterSpace()
    prev_aff = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    pts = []
    for nprobe, k_factor in itertools.product((8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256), (2, 3, 4, 6, 8, 12, 16, 24, 32, 48)):
        space.set_index_parameter(index, "nprobe", nprobe)
        refine.k_factor = k_factor
        best = float("inf")
        ids = None
        for _ in range(2):
            t0 = time.perf_counter()
            _, ids = index.search(queries, K)
            best = min(best, time.perf_counter() - t0)
        pts.append(dict(nprobe=nprobe, k_factor=k_factor, r=recall(ids, gt), us=best / len(queries) * 1e6))
    os.sched_setaffinity(0, prev_aff)

    faiss.omp_set_num_threads(threads)
    for target in TARGETS:
        ok = [p for p in pts if p["r"] >= target]
        if not ok:
            continue
        p = min(ok, key=lambda x: x["us"])
        space.set_index_parameter(index, "nprobe", p["nprobe"])
        refine.k_factor = p["k_factor"]
        best = float("inf")
        for _ in range(2):
            t0 = time.perf_counter()
            index.search(queries, K)
            best = min(best, time.perf_counter() - t0)
        qps = len(queries) / best
        print(f"  FAISS R>={target:.2f}: {p['us']:6.1f} us (1 thr) | {qps:7.0f} q/s ({threads} thr) | "
              f"nprobe={p['nprobe']} kf={p['k_factor']} R={p['r']:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faiss", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--f16", action="store_true", help="keep rerank vectors in float16")
    parser.add_argument("--tiered", action="store_true", help="use single-pass 64B TieredQ residual sketch + TieredQ fine")
    parser.add_argument("--bitplane", action="store_true", help="use bit-plane nested TieredQ (32B 2b -> 4b clipped PCA-256)")
    parser.add_argument("--fast-build", action="store_true", help="all-C++ streaming PCA-first builder + zero-reproj graph")
    parser.add_argument("--no-residual", action="store_true", help="disable residual encoding in bitplane mode")
    parser.add_argument("--beta", type=float, default=0.0, help="beta * cell_rms^2 fine bias weight")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    base_f16, queries, gt = load_dbpedia_test()
    print(f"DBpedia-1536 N={len(base_f16)} D={base_f16.shape[1]} Q={len(queries)} threads={args.threads} "
          f"f16={args.f16} fast_build={args.fast_build} bitplane={args.bitplane} residual={not args.no_residual} "
          f"tiered={args.tiered} beta={args.beta}", flush=True)

    if args.fast_build:
        from hyperhull_native import build_router

        inp = base_f16 if args.f16 else np.asarray(base_f16, dtype=np.float32)
        t0 = time.perf_counter()
        router, st = build_router(
            inp, coarse_lists=N_COARSE, fine_per_coarse=FINE_PER_COARSE, pca_dims=PCA_DIMS, coarse_dims=64,
            gamma=0.5, beta=args.beta, residual=not args.no_residual, bitplane=True,
            graph_k=GRAPH_K, graph_shortlist=64, graph_fine_cells=128, graph_rerank=40, graph_refine=350,
            graph_reverse=True, seed=42, n_threads=args.threads,
        )
        total_s = time.perf_counter() - t0
        vec_mb = len(base_f16) * base_f16.shape[1] * (2 if args.f16 else 4) / 2**20
        graph_mb = len(base_f16) * GRAPH_K * 4 / 2**20
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"FastBuild ({args.threads} thr): total={total_s:.2f}s (pca={st['pca_s']:.2f}s proj={st['project_s']:.2f}s "
              f"coarse={st['coarse_s']:.2f}s fine={st['fine_s']:.2f}s reorder={st['reorder_s']:.2f}s "
              f"quant={st['quantize_s']:.2f}s ctor={st['ctor_s']:.2f}s graph={st['graph_s']:.2f}s)", flush=True)
        print(f"Memory: vectors={vec_mb:.0f} MB, extra=~46 MB, graph={graph_mb:.0f} MB, peak_RSS={peak_gb:.2f} GB", flush=True)
    else:
        t_all = time.perf_counter()
        base_f32 = np.asarray(base_f16, dtype=np.float32) if not args.f16 else np.asarray(base_f16)
        t_cast = time.perf_counter() - t_all

        t0 = time.perf_counter()
        index, pstats = build_two_level_tieredq(base_f32, N_COARSE, FINE_PER_COARSE, seed=42, n_threads=args.threads, keep_f16=args.f16)
        part_s = time.perf_counter() - t0

        details = dict(pstats)
        t0 = time.perf_counter()
        arrays = native_arrays(index, pca_dims=PCA_DIMS, timings=details, rerank_f16=args.f16,
                               tiered=args.tiered, bitplane=args.bitplane, residual=not args.no_residual, beta=args.beta)
        arr_s = time.perf_counter() - t0
        if args.tiered:
            print(f"TieredQ shapes: fine={arrays['fine_shape']} sketch={arrays['sketch_shape']}", flush=True)

        t0 = time.perf_counter()
        router = make_router(arrays, prefix_dims=0 if (args.tiered or args.bitplane) else PREFIX_DIMS)
        ctor_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        gbuild = dict(shortlist=64, fine_cells=128, rerank=40 if (args.tiered or args.bitplane) else 60,
                      refine=0 if args.tiered else (350 if args.bitplane else 400))
        router.build_graph(GRAPH_K, **gbuild, reverse_edges=True, n_threads=args.threads)
        graph_s = time.perf_counter() - t0
        total_s = part_s + arr_s + ctor_s + graph_s

        vec_mb = arrays["vectors"].nbytes / 2**20
        extra_mb = extra_bytes(arrays) / 2**20
        graph_mb = len(base_f16) * GRAPH_K * 4 / 2**20
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

        print(f"Build ({args.threads} thr): total={total_s:.2f}s (part={part_s:.2f}s [coarse={details['coarse_s']:.2f} fine={details['fine_s']:.2f}] "
              f"arrays={arr_s:.2f}s [pca={details['pca_s']:.2f} proj={details['project_s']:.2f} quant={details['quantize_s']:.2f}] "
              f"ctor={ctor_s:.2f}s graph={graph_s:.2f}s) [f16->f32 cast={t_cast:.2f}s]", flush=True)
        print(f"Memory: vectors={vec_mb:.0f} MB, extra={extra_mb:.0f} MB, graph={graph_mb:.0f} MB, peak_RSS={peak_gb:.2f} GB", flush=True)

    prev_aff = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(2.0)  # let single-core turbo recover after 8-thread build
    router.search(queries[:64], K, n_threads=1, expand_k=GRAPH_K, **REF_CONFIGS[0][1])  # warmup
    print("\nReference configs (1 thread, pinned core 0, best of 3):", flush=True)
    for label, cfg in REF_CONFIGS:
        secs, (_, ids, stats) = timed_search(router, queries, cfg, n_threads=1)
        r = recall(ids, gt)
        us = secs / len(queries) * 1e6
        sk = stats[:, 0].mean()
        ex = stats[:, 2].mean()
        print(f"  {label}: R={r:.4f}  {us:6.1f} us/q  (sk={sk:6.0f} exp={ex:4.0f})  {format_stages(stats)}", flush=True)

    if args.sweep:
        print("\nFrontier sweep (1 thread, pinned core 0):", flush=True)
        rr_grid = ((16, 140), (20, 180), (24, 220), (30, 280), (40, 350), (50, 420), (60, 480)) if (args.bitplane or args.fast_build) else SWEEP_RR
        pts = []
        for (T, F), (V, R), (H, P, E) in itertools.product(SWEEP_SCAN, rr_grid, SWEEP_HOPS):
            cfg = dict(shortlist=T, fine_cells=F, rerank=V, refine=R, hops=H, expand_from=P, expand_exact=E)
            secs, (_, ids, stats) = timed_search(router, queries, cfg, n_threads=1, repeats=2)
            pts.append(dict(cfg=cfg, r=recall(ids, gt), us=secs / len(queries) * 1e6, stats=stats))
        for target in TARGETS:
            ok = [p for p in pts if p["r"] >= target]
            if not ok:
                continue
            p = min(ok, key=lambda x: x["us"])
            print(f"  BEST R>={target:.2f}: R={p['r']:.4f}  {p['us']:6.1f} us/q  {p['cfg']}  {format_stages(p['stats'])}", flush=True)

    os.sched_setaffinity(0, prev_aff)
    print(f"\nMulti-thread throughput ({args.threads} threads) on reference configs:", flush=True)
    for label, cfg in REF_CONFIGS:
        secs, (_, ids, _) = timed_search(router, queries, cfg, n_threads=args.threads)
        print(f"  {label}: {len(queries) / secs:7.0f} q/s  R={recall(ids, gt):.4f}", flush=True)

    if args.faiss:
        del router, arrays, index
        gc.collect()
        run_faiss_baseline(base_f32, queries, gt, args.threads)


if __name__ == "__main__":
    main()
