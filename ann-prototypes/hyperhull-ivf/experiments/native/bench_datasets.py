"""Multi-dataset benchmark: HyperHull-TieredQ (all-C++ FastBuild + bit-plane nested TieredQ + FP16 rerank)
vs FAISS IVF-PQ4fs+Refine, FAISS IVF-RaBitQfs (+RR, 1-bit & 4-bit)+Refine, and Spotify Annoy
on DBpedia-1536 (305k), SIFT-1M (1M), and GloVe-1.18M (1.18M).

Usage:
  uv run python experiments/native/bench_datasets.py dbpedia|sift|glove [--no-hh] [--faiss] [--rabitq] [--annoy] [--threads 8]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import itertools
import os
import resource
import time
from pathlib import Path

import numpy as np

from hyperhull_ivf.evaluate import K, recall
from hyperhull_native import build_router

DATA_DIR = Path.home() / "data" / "ann"
TARGETS = (0.90, 0.95, 0.99)
BENCH_CORE = 0
GRAPH_K = 16


def load_dataset(name: str):
    if name == "dbpedia":
        base = np.load(DATA_DIR / "dbp_base.npy", mmap_mode="r")
        queries = np.fromfile(DATA_DIR / "dbp_q.f32", dtype=np.float32).reshape(-1, 1536)
        gt = np.load(DATA_DIR / "dbp_gt.npy", mmap_mode="r")
        q_test = np.ascontiguousarray(queries[500:1000], dtype=np.float32)
        gt_test = np.ascontiguousarray(gt[500:1000, :K], dtype=np.int64)
        cfg = dict(coarse_lists=1024, fine_per_coarse=32, pca_dims=256, coarse_dims=64,
                   graph_shortlist=48, graph_fine_cells=96, graph_rerank=32, graph_refine=250,
                   faiss_spec="IVF1024,PQ192x4fs,Refine(Flat)")
        return base, base, q_test, gt_test, cfg
    if name == "sift":
        base_f32 = np.load(DATA_DIR / "sift_base.npy", mmap_mode="r")
        # SIFT descriptors are integers in [0, 255] -> exact in IEEE-754 float16 (0 precision loss, 2x less RAM/BW)
        base_hh = np.ascontiguousarray(base_f32, dtype=np.float16)
        queries = np.fromfile(DATA_DIR / "sift_q.f32", dtype=np.float32).reshape(-1, 128)
        gt = np.load(DATA_DIR / "sift_gt.npy", mmap_mode="r")
        q_test = np.ascontiguousarray(queries[500:1000], dtype=np.float32)
        gt_test = np.ascontiguousarray(gt[500:1000, :K], dtype=np.int64)
        cfg = dict(coarse_lists=1024, fine_per_coarse=32, pca_dims=128, coarse_dims=64,
                   graph_shortlist=32, graph_fine_cells=64, graph_rerank=24, graph_refine=160,
                   faiss_spec="IVF1024,PQ64x4fs,Refine(Flat)")
        return base_hh, base_f32, q_test, gt_test, cfg
    if name == "glove":
        raw = np.array(np.load(DATA_DIR / "glove_base.npy", mmap_mode="r"), dtype=np.float32, copy=True)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        q_raw = np.fromfile(DATA_DIR / "glove_q.f32", dtype=np.float32).reshape(-1, 100)[500:1000].copy()
        q_raw /= np.maximum(np.linalg.norm(q_raw, axis=1, keepdims=True), 1e-12)
        gt = np.load(DATA_DIR / "glove_gt.npy", mmap_mode="r")
        gt_test = np.ascontiguousarray(gt[500:1000, :K], dtype=np.int64)
        # Zero-pad 100 -> 128 dims (exact L2 preservation, satisfies dim % 16 == 0 and pca_dims == 128)
        base_pad = np.zeros((len(raw), 128), dtype=np.float16)
        base_pad[:, :100] = raw.astype(np.float16)
        q_pad = np.zeros((len(q_raw), 128), dtype=np.float32)
        q_pad[:, :100] = q_raw
        cfg = dict(coarse_lists=1024, fine_per_coarse=32, pca_dims=128, coarse_dims=64,
                   graph_shortlist=48, graph_fine_cells=96, graph_rerank=32, graph_refine=200,
                   faiss_spec="IVF1024,PQ50x4fs,Refine(Flat)")
        return base_pad, (raw, q_raw), q_pad, gt_test, cfg
    raise ValueError(f"unknown dataset: {name}")


def timed(fn, repeats: int = 3):
    best_s, best_out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        if dt < best_s:
            best_s, best_out = dt, out
    return best_s, best_out


def format_stages(stats: np.ndarray) -> str:
    us = stats[:, 3:10].mean(0) / 1e3
    names = ("proj", "crs", "fine", "skt", "ref", "rrk", "exp")
    return " ".join(f"{n}={v:.1f}" for n, v in zip(names, us))


def run_faiss(name: str, base_f, q_f, gt, spec: str, threads: int):
    import faiss

    base_f32 = np.ascontiguousarray(base_f, dtype=np.float32)
    faiss.omp_set_num_threads(threads)
    t0 = time.perf_counter()
    index = faiss.index_factory(base_f32.shape[1], spec)
    index.train(base_f32)
    index.add(base_f32)
    build_s = time.perf_counter() - t0
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"\n[FAISS {spec}] build={build_s:.2f}s ({threads} thr) peak_RSS={rss_gb:.2f} GB", flush=True)

    faiss.omp_set_num_threads(1)
    refine = faiss.downcast_index(index)
    space = faiss.ParameterSpace()
    prev = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(2.0)
    pts = []
    nprobes = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    kfs = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    for nprobe, kf in itertools.product(nprobes, kfs):
        space.set_index_parameter(index, "nprobe", nprobe)
        refine.k_factor = kf
        dt, (_, ids) = timed(lambda: index.search(q_f, K), repeats=2)
        pts.append(dict(nprobe=nprobe, kf=kf, r=recall(ids, gt), us=dt / len(q_f) * 1e6))
    os.sched_setaffinity(0, prev)

    faiss.omp_set_num_threads(threads)
    for target in TARGETS:
        ok = [p for p in pts if p["r"] >= target]
        if not ok:
            print(f"  FAISS R>={target:.2f}: not reached (max R={max(p['r'] for p in pts):.4f})", flush=True)
            continue
        p = min(ok, key=lambda x: x["us"])
        space.set_index_parameter(index, "nprobe", p["nprobe"])
        refine.k_factor = p["kf"]
        dt, _ = timed(lambda: index.search(q_f, K), repeats=3)
        print(f"  FAISS R>={target:.2f}: {p['us']:6.1f} us (1 thr) | {len(q_f) / dt:7.0f} q/s ({threads} thr) | "
              f"nprobe={p['nprobe']} kf={p['kf']} R={p['r']:.4f}", flush=True)
    del index, base_f32
    gc.collect()


def run_annoy(name: str, base_f, q_f, gt, threads: int, n_trees: int = 100):
    from annoy import AnnoyIndex

    base_f32 = np.ascontiguousarray(base_f, dtype=np.float32)
    q_f32 = np.ascontiguousarray(q_f, dtype=np.float32)
    metric = "angular" if name == "glove" else "euclidean"
    t0 = time.perf_counter()
    idx = AnnoyIndex(base_f32.shape[1], metric)
    for i in range(len(base_f32)):
        idx.add_item(i, base_f32[i])
    t_add = time.perf_counter() - t0
    t1 = time.perf_counter()
    idx.build(n_trees, n_jobs=threads)
    t_tree = time.perf_counter() - t1
    build_s = t_add + t_tree
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"\n[Annoy n_trees={n_trees} metric={metric}] build={build_s:.2f}s (add={t_add:.2f}s trees={t_tree:.2f}s, {threads} thr) "
          f"peak_RSS={rss_gb:.2f} GB", flush=True)

    q_list = [q_f32[i] for i in range(len(q_f32))]
    search_ks = (100, 200, 400, 800, 1500, 3000, 6000, 12000, 25000, 50000, 100000, 200000, 400000)

    def search_1thr(sk: int):
        return np.array([idx.get_nns_by_vector(q, K, search_k=sk) for q in q_list], dtype=np.int64)

    prev = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(2.0)
    # warmup
    search_1thr(search_ks[0])
    pts = []
    for sk in search_ks:
        if sk > len(base_f32) * 2:
            break
        reps = 1 if (sk >= 50000 or (name == "dbpedia" and sk >= 12000)) else 2
        dt, ids = timed(lambda: search_1thr(sk), repeats=reps)
        r = recall(ids, gt)
        us = dt / len(q_list) * 1e6
        pts.append(dict(sk=sk, r=r, us=us))
        print(f"    annoy sk={sk:6d}: {us:8.1f} us/q R={r:.4f}", flush=True)
        if r >= 0.993 or dt > 15.0:
            break
    os.sched_setaffinity(0, prev)

    chunks = [q_list[i::threads] for i in range(threads)]
    for target in TARGETS:
        ok = [p for p in pts if p["r"] >= target]
        if not ok:
            print(f"  Annoy R>={target:.2f}: not reached (max R={max(p['r'] for p in pts):.4f})", flush=True)
            continue
        p = min(ok, key=lambda x: x["us"])
        sk = p["sk"]

        def run_mt():
            with ThreadPoolExecutor(max_workers=threads) as ex:
                list(ex.map(lambda qs: [idx.get_nns_by_vector(q, K, search_k=sk) for q in qs], chunks))

        dt_mt, _ = timed(run_mt, repeats=3)
        print(f"  Annoy R>={target:.2f}: {p['us']:6.1f} us (1 thr) | {len(q_list) / dt_mt:7.0f} q/s ({threads} thr) | "
              f"search_k={sk} R={p['r']:.4f}", flush=True)
    del idx, base_f32
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("dbpedia", "sift", "glove"))
    ap.add_argument("--no-hh", action="store_true")
    ap.add_argument("--faiss", action="store_true")
    ap.add_argument("--rabitq", action="store_true")
    ap.add_argument("--annoy", action="store_true")
    ap.add_argument("--annoy-trees", type=int, default=100)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()

    base_hh, base_faiss, q_hh, gt, cfg = load_dataset(args.dataset)
    print(f"=== {args.dataset.upper()} N={len(base_hh)} D={base_hh.shape[1]} Q={len(q_hh)} threads={args.threads} ===", flush=True)

    if not args.no_hh:
        t0 = time.perf_counter()
        router, st = build_router(
            base_hh,
            coarse_lists=cfg["coarse_lists"],
            fine_per_coarse=cfg["fine_per_coarse"],
            pca_dims=cfg["pca_dims"],
            coarse_dims=cfg["coarse_dims"],
            gamma=0.5,
            beta=0.0,
            residual=True,
            bitplane=True,
            graph_k=GRAPH_K,
            graph_shortlist=cfg["graph_shortlist"],
            graph_fine_cells=cfg["graph_fine_cells"],
            graph_rerank=cfg["graph_rerank"],
            graph_refine=cfg["graph_refine"],
            graph_reverse=True,
            seed=42,
            n_threads=args.threads,
        )
        total_s = time.perf_counter() - t0
        peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"FastBuild ({args.threads} thr): total={total_s:.2f}s (no_graph={total_s - st['graph_s']:.2f}s: "
              f"pca={st['pca_s']:.2f}s proj={st['project_s']:.2f}s coarse={st['coarse_s']:.2f}s fine={st['fine_s']:.2f}s "
              f"reorder={st['reorder_s']:.2f}s quant={st['quantize_s']:.2f}s ctor={st['ctor_s']:.2f}s | graph={st['graph_s']:.2f}s) "
              f"peak_RSS={peak_gb:.2f} GB", flush=True)

        # Frontier sweep on pinned core 0
        if args.dataset == "dbpedia":
            scans = ((16, 28), (16, 36), (24, 60), (32, 80), (32, 100), (48, 120),
                     (128, 350), (160, 450), (192, 550), (192, 650), (256, 750))
            rrs = ((16, 120), (20, 160), (28, 220), (40, 320), (55, 420), (60, 480))
            hops = ((1, 10, 5), (1, 16, 8), (2, 16, 8), (2, 20, 10), (1, 30, 20), (2, 30, 15))
        elif args.dataset == "sift":
            scans = ((8, 24), (16, 48), (24, 72), (32, 110), (48, 180), (64, 260), (96, 400), (128, 550), (160, 750))
            rrs = ((14, 80), (18, 120), (24, 160), (36, 240), (48, 320))
            hops = ((1, 10, 5), (2, 16, 8), (2, 20, 12), (2, 28, 16))
        else:  # glove
            scans = ((16, 40), (24, 64), (32, 96), (48, 160), (64, 240), (96, 360), (128, 500), (192, 800), (256, 1200))
            rrs = ((16, 120), (24, 180), (36, 260), (48, 350), (64, 480))
            hops = ((1, 12, 6), (2, 16, 8), (2, 20, 12), (2, 30, 18), (2, 36, 24))

        prev = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {BENCH_CORE})
        time.sleep(2.5)
        # warmup
        router.search(q_hh[:64], K, n_threads=1, shortlist=scans[0][0], fine_cells=scans[0][1],
                      rerank=rrs[0][0], refine=rrs[0][1], hops=1, expand_from=10, expand_k=GRAPH_K, expand_exact=5)
        pts = []
        for (T, F), (V, R), (H, P, E) in itertools.product(scans, rrs, hops):
            p = dict(shortlist=T, fine_cells=F, rerank=V, refine=R, hops=H, expand_from=P, expand_k=GRAPH_K, expand_exact=E)
            dt, (_, ids, stats) = timed(lambda: router.search(q_hh, K, n_threads=1, **p), repeats=2)
            pts.append(dict(p=p, r=recall(ids, gt), us=dt / len(q_hh) * 1e6, stats=stats))

        best_by_target = {}
        for target in TARGETS:
            ok = [x for x in pts if x["r"] >= target]
            if not ok:
                print(f"  HH R>={target:.2f}: not reached (max R={max(x['r'] for x in pts):.4f})", flush=True)
                continue
            b = min(ok, key=lambda x: x["us"])
            dt, (_, ids, stats) = timed(lambda: router.search(q_hh, K, n_threads=1, **b["p"]), repeats=3)
            b["us"] = dt / len(q_hh) * 1e6
            b["stats"] = stats
            best_by_target[target] = b
        os.sched_setaffinity(0, prev)

        for target, b in best_by_target.items():
            dt_mt, _ = timed(lambda: router.search(q_hh, K, n_threads=args.threads, **b["p"]), repeats=3)
            qps = len(q_hh) / dt_mt
            print(f"  HH R>={target:.2f}: {b['us']:6.1f} us (1 thr) | {qps:7.0f} q/s ({args.threads} thr) | "
                  f"R={b['r']:.4f} sk={b['stats'][:,0].mean():5.0f} | {format_stages(b['stats'])} | {b['p']}", flush=True)

        del router
    del base_hh
    gc.collect()

    if args.dataset == "glove":
        raw_b, raw_q = base_faiss
    else:
        raw_b, raw_q = base_faiss, q_hh
    raw_dim = raw_b.shape[1]

    if args.faiss:
        run_faiss(args.dataset, raw_b, raw_q, gt, cfg["faiss_spec"], args.threads)

    if args.rabitq:
        nlist = cfg["coarse_lists"]
        for spec in (
            f"RR{raw_dim},IVF{nlist},RaBitQfs,Refine(Flat)",
            f"IVF{nlist},RaBitQfs,Refine(Flat)",
            f"RR{raw_dim},IVF{nlist},RaBitQfs4,Refine(Flat)",
        ):
            run_faiss(args.dataset, raw_b, raw_q, gt, spec, args.threads)

    if args.annoy:
        run_annoy(args.dataset, raw_b, raw_q, gt, args.threads, n_trees=args.annoy_trees)


if __name__ == "__main__":
    main()
