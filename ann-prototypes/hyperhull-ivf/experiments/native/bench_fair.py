"""Fair, process-isolated ANN benchmark across fixed Recall@10 targets (0.90, 0.95, 0.99).

Each (dataset, method) runs in its own fresh subprocess so that:
  - Peak Build RAM = OS kernel VmHWM during dataset load + index build
  - Query RAM      = OS kernel VmRSS during serving (after freeing input arrays + malloc_trim(0))
  - 1-thr Latency  = pinned single core (core 0), best of 3 runs on the winning config per recall target
  - 8-thr QPS      = all threads, best of 3 runs on the same single-thread-optimal config

Methods:
  hyperhull       HyperHull-TieredQ (FastBuild + bit-plane nested TieredQ + FP16 rerank + 16-NN graph)
  faiss_flat      FAISS IVF{nlist},Flat (exact list scan, no codes)
  faiss_pq4fs     FAISS IVF1024,PQ{M}x4fs,Refine(Flat)
  faiss_rabitq1   FAISS RR{D},IVF1024,RaBitQfs,Refine(Flat)   (1-bit FastScan RaBitQ + random rotation)
  faiss_rabitq1nr FAISS IVF1024,RaBitQfs,Refine(Flat)         (1-bit FastScan RaBitQ, no rotation)
  faiss_rabitq4   FAISS RR{D},IVF1024,RaBitQfs4,Refine(Flat)  (4-bit FastScan RaBitQ + random rotation)
  annoy           Spotify Annoy (n_trees=100)
  tieredq_flat    TieredQ IVF-Flat FP32 (repo root library; runs under TIEREDQ_PYTHON, default <repo>/.venv)
  tieredq_sq8     TieredQ IVF-Flat SQ8 rows
  ivftq_<b>       faiss-tieredq IndexIVFTieredQ (#55 plugin), b bits/dim TieredQ fast-scan codes, fp16 coarse quantizer,
                  no rerank (e.g. ivftq_2, ivftq_3.5); module from FAISS_TIEREDQ_PATH (default playground target dir)
  tqivf_<b>       TieredQ's own TieredQIVFIndex at b bits/dim, same nlist (runs under TIEREDQ_PYTHON)

Usage:
  uv run python experiments/native/bench_fair.py dbpedia|sift|glove [--methods m1,m2,...] [--threads 8]
      [--hh '{"graph_cells": false}'] [--tag name]
  --hh overrides build_router keyword arguments of the hyperhull worker (JSON); --tag suffixes the result files.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from hyperhull_ivf.evaluate import K, recall

DATA_DIR = Path.home() / "data" / "ann"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
TARGETS = (0.90, 0.95, 0.99)
BENCH_CORE = 0
GRAPH_K = 16
ANNOY_TREES = 100
# tieredq is installed in the TieredQ root venv, not in this one; its workers run there (hyperhull_ivf via PYTHONPATH).
TIEREDQ_PYTHON = os.environ.get("TIEREDQ_PYTHON", str(Path(__file__).resolve().parents[4] / ".venv" / "bin" / "python"))
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (str(Path(__file__).resolve().parents[2] / "src"), os.environ.get("PYTHONPATH", "")) if p
)
FAISS_TIEREDQ_PATH = os.environ.get("FAISS_TIEREDQ_PATH", "/home/sean/projects/playground/experiments/faiss_tieredq_pkg")
DEFAULT_METHODS = ("hyperhull", "faiss_pq4fs", "faiss_rabitq1", "faiss_rabitq1nr", "faiss_rabitq4", "annoy")


def exact_subset_gt(dataset: str, n: int, base_f32: np.ndarray, q_f32: np.ndarray) -> np.ndarray:
    """Exact L2 top-K ground truth on the first `n` rows, cached in .cache/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gt_path = CACHE_DIR / f"gt_{dataset}_{n}_{len(q_f32)}.npy"
    if gt_path.exists():
        return np.load(gt_path)
    import faiss

    idx = faiss.IndexFlatL2(base_f32.shape[1])
    idx.add(np.ascontiguousarray(base_f32, dtype=np.float32))
    _, ids = idx.search(np.ascontiguousarray(q_f32, dtype=np.float32), K)
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    np.save(gt_path, ids)
    return ids


def ensure_subset_gt(dataset: str, n: int) -> None:
    """Precompute subset GT in the parent process so workers don't pollute their VmHWM."""
    if n <= 0:
        return
    gt_path = CACHE_DIR / f"gt_{dataset}_{n}_500.npy"
    if gt_path.exists():
        return
    if dataset == "dbpedia":
        xb = np.ascontiguousarray(np.load(DATA_DIR / "dbp_base.npy", mmap_mode="r")[:n], dtype=np.float32)
        xq = np.ascontiguousarray(np.fromfile(DATA_DIR / "dbp_q.f32", dtype=np.float32).reshape(-1, 1536)[500:1000])
    elif dataset == "sift":
        xb = np.ascontiguousarray(np.load(DATA_DIR / "sift_base.npy", mmap_mode="r")[:n], dtype=np.float32)
        xq = np.ascontiguousarray(np.fromfile(DATA_DIR / "sift_q.f32", dtype=np.float32).reshape(-1, 128)[500:1000])
    elif dataset == "glove":
        xb = np.array(np.load(DATA_DIR / "glove_base.npy", mmap_mode="r")[:n], dtype=np.float32, copy=True)
        xb /= np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-12)
        xq = np.fromfile(DATA_DIR / "glove_q.f32", dtype=np.float32).reshape(-1, 100)[500:1000].copy()
        xq /= np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1e-12)
    else:
        raise ValueError(dataset)
    exact_subset_gt(dataset, n, xb, xq)


def proc_mem_mb() -> tuple[float, float]:
    """Return (VmRSS_MB, VmHWM_MB) from Linux /proc/self/status."""
    rss_kb = hwm_kb = 0
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = int(line.split()[1])
    return rss_kb / 1024.0, hwm_kb / 1024.0


def release_heap() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def reset_peak_rss() -> None:
    """Reset VmHWM to the current RSS (Linux clear_refs 5), so a later VmHWM read covers only what follows."""
    with open("/proc/self/clear_refs", "w", encoding="utf-8") as fh:
        fh.write("5")


def measured_build(build, base: np.ndarray):
    """Run build() with a fresh peak counter. Returns (result, seconds, memory dict in MB).

    input_mb is the resident set just before the build (loaded vectors + queries + GT + libraries),
    build_peak_mb the VmHWM during the build alone (input included, loading excluded),
    build_extra_mb = build_peak_mb - input_mb, the memory the index build adds on top of its input.
    """
    _, load_peak_mb = proc_mem_mb()
    release_heap()
    reset_peak_rss()
    input_mb, _ = proc_mem_mb()
    t0 = time.perf_counter()
    result = build()
    build_s = time.perf_counter() - t0
    _, build_peak_mb = proc_mem_mb()
    mem = dict(load_peak_mb=load_peak_mb, input_mb=input_mb, input_vectors_mb=base.nbytes / 2**20,
               build_peak_mb=build_peak_mb,
               build_extra_mb=build_peak_mb - input_mb)
    return result, build_s, mem


def timed(fn, repeats: int = 3):
    best_s, best_out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        if dt < best_s:
            best_s, best_out = dt, out
    return best_s, best_out


def load_for_method(dataset: str, method: str, n: int):
    """Load only the exact arrays needed by `method` so VmHWM reflects realistic usage."""
    sl = slice(0, n) if n > 0 else slice(None)
    small = 0 < n <= 150_000
    nlist = 256 if small else 1024

    def load_gt(full_file: str) -> np.ndarray:
        if n > 0:
            return np.ascontiguousarray(np.load(CACHE_DIR / f"gt_{dataset}_{n}_500.npy"), dtype=np.int64)
        return np.ascontiguousarray(np.load(DATA_DIR / full_file, mmap_mode="r")[500:1000, :K], dtype=np.int64)

    if dataset == "dbpedia":
        queries = np.fromfile(DATA_DIR / "dbp_q.f32", dtype=np.float32).reshape(-1, 1536)
        q_test = np.ascontiguousarray(queries[500:1000], dtype=np.float32)
        gt = load_gt("dbp_gt.npy")
        base_mm = np.load(DATA_DIR / "dbp_base.npy", mmap_mode="r")[sl]
        cfg = dict(
            nlist=nlist, fine_per_coarse=32, pca_dims=256, coarse_dims=64,
            graph_shortlist=32 if small else 48, graph_fine_cells=64 if small else 96,
            graph_rerank=24 if small else 32, graph_refine=180 if small else 250,
            pq_m=192, raw_dim=1536, metric="euclidean", small=small,
        )
        if method == "hyperhull":
            return np.array(base_mm, dtype=np.float16, copy=True), q_test, gt, cfg
        return np.array(base_mm, dtype=np.float32, copy=True), q_test, gt, cfg

    if dataset == "sift":
        queries = np.fromfile(DATA_DIR / "sift_q.f32", dtype=np.float32).reshape(-1, 128)
        q_test = np.ascontiguousarray(queries[500:1000], dtype=np.float32)
        gt = load_gt("sift_gt.npy")
        base_mm = np.load(DATA_DIR / "sift_base.npy", mmap_mode="r")[sl]
        cfg = dict(
            nlist=nlist, fine_per_coarse=32, pca_dims=128, coarse_dims=64,
            graph_shortlist=24 if small else 32, graph_fine_cells=48 if small else 64,
            graph_rerank=20 if small else 24, graph_refine=140 if small else 160,
            pq_m=64, raw_dim=128, metric="euclidean", small=small,
        )
        if method == "hyperhull":
            return np.array(base_mm, dtype=np.float16, copy=True), q_test, gt, cfg
        return np.array(base_mm, dtype=np.float32, copy=True), q_test, gt, cfg

    if dataset == "glove":
        raw = np.array(np.load(DATA_DIR / "glove_base.npy", mmap_mode="r")[sl], dtype=np.float32, copy=True)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        q_raw = np.fromfile(DATA_DIR / "glove_q.f32", dtype=np.float32).reshape(-1, 100)[500:1000].copy()
        q_raw /= np.maximum(np.linalg.norm(q_raw, axis=1, keepdims=True), 1e-12)
        gt = load_gt("glove_gt.npy")
        cfg = dict(
            nlist=nlist, fine_per_coarse=32, pca_dims=128, coarse_dims=64,
            graph_shortlist=32 if small else 48, graph_fine_cells=64 if small else 96,
            graph_rerank=24 if small else 32, graph_refine=160 if small else 200,
            pq_m=50, raw_dim=100, metric="angular", small=small,
        )
        if method == "hyperhull":
            base_pad = np.zeros((len(raw), 128), dtype=np.float16)
            base_pad[:, :100] = raw.astype(np.float16)
            del raw
            release_heap()
            q_pad = np.zeros((len(q_raw), 128), dtype=np.float32)
            q_pad[:, :100] = q_raw
            return base_pad, q_pad, gt, cfg
        return raw, q_raw, gt, cfg

    raise ValueError(f"unknown dataset: {dataset}")


def widen_grid(scans: tuple, rrs: tuple, hops: tuple, nlist: int, has_graph: bool) -> tuple[tuple, tuple, tuple]:
    """Wider scans / reranks so plain search can reach R@10 0.99, plus a no-hop config.

    A graph build keeps its hop configs next to hops=0, so its frontier contains the plain-search frontier of the
    same partition; a graph_k=0 build gets hops=0 only (the router ignores hops without a graph).
    """
    widen = (1.5, 2.0, 3.0)
    (t_last, f_last), (v_last, r_last) = scans[-1], rrs[-1]
    wider_scans = tuple(dict.fromkeys((min(round(t_last * w), nlist), round(f_last * w)) for w in widen))
    wider_rrs = tuple((round(v_last * w), round(r_last * w)) for w in widen[:2])
    no_hop = ((0, 0, 0),)
    return scans + wider_scans, rrs + wider_rrs, no_hop + hops if has_graph else no_hop


def worker_hyperhull(dataset: str, n: int, threads: int, overrides: dict) -> dict:
    from hyperhull_native import build_router

    base, q, gt, cfg = load_for_method(dataset, "hyperhull", n)
    build_args = dict(
        coarse_lists=cfg["nlist"],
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
        n_threads=threads,
    )
    build_args.update(overrides)
    (router, st), build_s, mem = measured_build(lambda: build_router(base, **build_args), base)

    del base
    release_heap()

    if cfg["small"]:
        if dataset == "dbpedia":
            scans = ((8, 16), (12, 24), (16, 36), (24, 56), (32, 80), (48, 120), (64, 180), (96, 260), (128, 360))
            rrs = ((14, 100), (20, 140), (28, 200), (40, 300), (55, 420))
            hops = ((1, 10, 5), (1, 16, 8), (2, 16, 8), (2, 20, 12), (2, 28, 16))
        elif dataset == "sift":
            scans = ((4, 12), (8, 24), (12, 36), (16, 56), (24, 90), (32, 130), (48, 200), (64, 280), (96, 400))
            rrs = ((12, 64), (16, 100), (24, 150), (36, 220), (48, 300))
            hops = ((1, 10, 5), (2, 14, 8), (2, 20, 12), (2, 28, 16))
        else:  # glove 100k
            scans = ((8, 24), (16, 48), (24, 80), (32, 120), (48, 180), (64, 260), (96, 400), (128, 560), (160, 720))
            rrs = ((16, 100), (24, 160), (36, 240), (48, 320), (64, 440))
            hops = ((1, 12, 6), (2, 16, 8), (2, 24, 14), (2, 32, 20))
    elif dataset == "dbpedia":
        scans = ((16, 28), (16, 36), (24, 60), (32, 80), (32, 100), (48, 120),
                 (128, 350), (160, 450), (192, 550), (192, 650), (256, 750))
        rrs = ((16, 120), (20, 160), (28, 220), (40, 320), (55, 420), (60, 480))
        hops = ((1, 10, 5), (1, 16, 8), (2, 16, 8), (2, 20, 10), (1, 30, 20), (2, 30, 15))
    elif dataset == "sift":
        scans = ((8, 24), (16, 48), (24, 72), (32, 110), (48, 180), (64, 260), (96, 400), (128, 550), (160, 750))
        rrs = ((14, 80), (18, 120), (24, 160), (36, 240), (48, 320))
        hops = ((1, 10, 5), (2, 16, 8), (2, 20, 12), (2, 28, 16))
    else:
        scans = ((16, 40), (24, 64), (32, 96), (48, 160), (64, 240), (96, 360), (128, 500), (192, 800), (256, 1200))
        rrs = ((16, 120), (24, 180), (36, 260), (48, 350), (64, 480))
        hops = ((1, 12, 6), (2, 16, 8), (2, 20, 12), (2, 30, 18), (2, 36, 24))

    has_graph = build_args["graph_k"] > 0
    scans, rrs, hops = widen_grid(scans, rrs, hops, cfg["nlist"], has_graph)
    warm_hop = hops[-1]
    warm = dict(shortlist=scans[0][0], fine_cells=scans[0][1], rerank=rrs[0][0], refine=rrs[0][1],
                hops=warm_hop[0], expand_from=warm_hop[1], expand_k=GRAPH_K, expand_exact=warm_hop[2])
    router.search(q[:64], K, n_threads=threads, **warm)
    query_rss_mb, _ = proc_mem_mb()

    prev = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(1.5)
    router.search(q[:64], K, n_threads=1, **warm)
    pts = []
    for (T, F), (V, R), (H, P, E) in itertools.product(scans, rrs, hops):
        p = dict(shortlist=T, fine_cells=F, rerank=V, refine=R, hops=H, expand_from=P, expand_k=GRAPH_K, expand_exact=E)
        dt, (_, ids, _) = timed(lambda: router.search(q, K, n_threads=1, **p), repeats=1)
        pts.append(dict(p=p, r=float(recall(ids, gt)), us=dt / len(q) * 1e6))

    results = {}
    for target in TARGETS:
        ok = sorted([x for x in pts if x["r"] >= target], key=lambda x: x["us"])[:3]
        if not ok:
            continue
        best = None
        for cand in ok:
            dt, (_, ids, stats) = timed(lambda: router.search(q, K, n_threads=1, **cand["p"]), repeats=3)
            us = dt / len(q) * 1e6
            if best is None or us < best["us"]:
                best = dict(p=cand["p"], r=float(recall(ids, gt)), us=us, sk=float(stats[:, 0].mean()))
        results[f"{target:.2f}"] = best
    os.sched_setaffinity(0, prev)

    for key, b in results.items():
        dt_mt, _ = timed(lambda: router.search(q, K, n_threads=threads, **b["p"]), repeats=3)
        b["qps"] = len(q) / dt_mt

    post_rss_mb, _ = proc_mem_mb()
    return dict(
        method="hyperhull",
        label="HyperHull (FP16 rerank)",
        dataset=dataset,
        n=n,
        build_s=build_s,
        build_no_graph_s=build_s - float(st["graph_s"]),
        build_stats={k: float(v) for k, v in st.items()},
        build_overrides=overrides,
        **mem,
        query_rss_mb=max(query_rss_mb, post_rss_mb),
        max_recall=max(x["r"] for x in pts),
        targets=results,
    )


def worker_faiss(dataset: str, method: str, n: int, threads: int) -> dict:
    import faiss

    base, q, gt, cfg = load_for_method(dataset, method, n)
    nlist, dim, pq_m = cfg["nlist"], cfg["raw_dim"], cfg["pq_m"]
    specs = {
        "faiss_flat": (f"IVF{nlist},Flat", "FAISS IVF-Flat"),
        "faiss_pq4fs": (f"IVF{nlist},PQ{pq_m}x4fs,Refine(Flat)", f"FAISS IVF-PQ{pq_m}x4fs+Refine"),
        "faiss_rabitq1": (f"RR{dim},IVF{nlist},RaBitQfs,Refine(Flat)", "FAISS RR+IVF-RaBitQ1fs+Refine"),
        "faiss_rabitq1nr": (f"IVF{nlist},RaBitQfs,Refine(Flat)", "FAISS IVF-RaBitQ1fs+Refine"),
        "faiss_rabitq4": (f"RR{dim},IVF{nlist},RaBitQfs4,Refine(Flat)", "FAISS RR+IVF-RaBitQ4fs+Refine"),
    }
    spec, label = specs[method]

    faiss.omp_set_num_threads(threads)

    def build():
        idx = faiss.index_factory(dim, spec)
        idx.train(base)
        idx.add(base)
        return idx

    index, build_s, mem = measured_build(build, base)

    del base
    release_heap()

    has_refine = "Refine" in spec
    refine = faiss.downcast_index(index) if has_refine else None
    space = faiss.ParameterSpace()
    space.set_index_parameter(index, "nprobe", 8)

    def set_kf(kf: int) -> None:
        if has_refine:
            refine.k_factor = kf

    set_kf(4)
    faiss.omp_set_num_threads(threads)
    index.search(q[:32], K)
    query_rss_mb, _ = proc_mem_mb()

    faiss.omp_set_num_threads(1)
    prev = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(1.5)
    index.search(q[:32], K)

    nprobes = (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128) if cfg["small"] else (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    kfs = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64) if has_refine else (1,)
    pts = []
    for nprobe in nprobes:
        space.set_index_parameter(index, "nprobe", nprobe)
        for kf in kfs:
            set_kf(kf)
            dt, (_, ids) = timed(lambda: index.search(q, K), repeats=1)
            r = float(recall(ids, gt))
            us = dt / len(q) * 1e6
            pts.append(dict(p=dict(nprobe=nprobe, kf=kf), r=r, us=us))
            if r >= 0.993:
                break

    results = {}
    for target in TARGETS:
        ok = sorted([x for x in pts if x["r"] >= target], key=lambda x: x["us"])[:3]
        if not ok:
            continue
        best = None
        for cand in ok:
            space.set_index_parameter(index, "nprobe", cand["p"]["nprobe"])
            set_kf(cand["p"]["kf"])
            dt, (_, ids) = timed(lambda: index.search(q, K), repeats=3)
            us = dt / len(q) * 1e6
            if best is None or us < best["us"]:
                best = dict(p=cand["p"], r=float(recall(ids, gt)), us=us)
        results[f"{target:.2f}"] = best
    os.sched_setaffinity(0, prev)

    faiss.omp_set_num_threads(threads)
    for key, b in results.items():
        space.set_index_parameter(index, "nprobe", b["p"]["nprobe"])
        set_kf(b["p"]["kf"])
        dt_mt, _ = timed(lambda: index.search(q, K), repeats=3)
        b["qps"] = len(q) / dt_mt

    post_rss_mb, _ = proc_mem_mb()
    return dict(
        method=method,
        label=label,
        spec=spec,
        dataset=dataset,
        n=n,
        build_s=build_s,
        **mem,
        query_rss_mb=max(query_rss_mb, post_rss_mb),
        max_recall=max(x["r"] for x in pts),
        targets=results,
    )


def worker_tieredq(dataset: str, method: str, n: int, threads: int) -> dict:
    """TieredQ IVF-Flat (exact list scan, e-means lists, list-major GEMM batch engine), FP32 or SQ8 rows.

    Lists: the library default (about sqrt(rows), a power of two). Recall depends on nprobe only.
    Runs under TIEREDQ_PYTHON (the TieredQ root venv), see main().
    """
    import tieredq

    base, q, gt, cfg = load_for_method(dataset, method, n)
    storage = "sq8" if method == "tieredq_sq8" else "fp32"
    label = f"TieredQ IVF-Flat {storage.upper()}"
    omp_threads = ctypes.CDLL("libgomp.so.1").omp_set_num_threads  # tieredq exposes no thread setter
    omp_threads(threads)

    def build():
        idx = tieredq.TieredQIVFFlatIndex(base.shape[1], storage=storage)
        idx.build(base)
        return idx

    index, build_s, mem = measured_build(build, base)
    del base
    release_heap()
    index.search(q[:32], K, nprobe=8)
    query_rss_mb, _ = proc_mem_mb()

    def search(nprobe: int):
        return index.search(q, K, nprobe=nprobe)[1].astype(np.int64)

    prev = os.sched_getaffinity(0)
    omp_threads(1)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(1.5)
    pts = []
    for nprobe in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        if nprobe > index.lists:
            break
        dt, ids = timed(lambda: search(nprobe), repeats=1)
        r = float(recall(ids, gt))
        pts.append(dict(p=dict(nprobe=nprobe), r=r, us=dt / len(q) * 1e6))
        if r >= 0.993:
            break
    results = {}
    for target in TARGETS:
        ok = [x for x in pts if x["r"] >= target]
        if not ok:
            continue
        nprobe = min(ok, key=lambda x: x["us"])["p"]["nprobe"]
        dt, ids = timed(lambda: search(nprobe), repeats=3)
        results[f"{target:.2f}"] = dict(p=dict(nprobe=nprobe), r=float(recall(ids, gt)), us=dt / len(q) * 1e6)
    os.sched_setaffinity(0, prev)
    omp_threads(threads)

    for b in results.values():
        dt_mt, _ = timed(lambda: search(b["p"]["nprobe"]), repeats=3)
        b["qps"] = len(q) / dt_mt

    post_rss_mb, _ = proc_mem_mb()
    return dict(
        method=method, label=label, spec=f"lists={index.lists} storage={storage}", dataset=dataset, n=n,
        build_s=build_s, **mem, query_rss_mb=max(query_rss_mb, post_rss_mb),
        max_recall=max(x["r"] for x in pts), targets=results,
    )


def worker_ivftq(dataset: str, method: str, n: int, threads: int) -> dict:
    """faiss-tieredq IndexIVFTieredQ: TieredQ fast-scan codes at `bits` per dimension in Faiss IVF lists, L2,
    binary16 coarse quantizer, same nlist as the FAISS workers. Recall comes from the codes alone (no rerank tier)."""
    library = method.startswith("tqivf_")
    bits = float(method.split("_", 1)[1])
    base, q, gt, cfg = load_for_method(dataset, method, n)
    nlist, dim = cfg["nlist"], base.shape[1]
    code_bits = int(round(bits * dim))
    label = f"{'TieredQIVFIndex' if library else 'IVF-TieredQ plugin'} {bits:g} b/dim"
    omp_threads = ctypes.CDLL("libgomp.so.1").omp_set_num_threads
    omp_threads(threads)

    def build():
        if library:
            import tieredq

            idx = tieredq.TieredQIVFIndex(dim, code_bits, lists=nlist, metric="l2", seed=1)
            idx.build(base)
            return idx
        sys.path.insert(0, FAISS_TIEREDQ_PATH)
        from faiss_tieredq import IndexIVFTieredQ

        idx = IndexIVFTieredQ(dim, nlist, code_bits, metric="l2", quantizer="fp16")
        idx.train(base)
        idx.add(base)
        return idx

    index, build_s, mem = measured_build(build, base)
    del base
    release_heap()
    index.search(q[:32], K, nprobe=8)
    query_rss_mb, _ = proc_mem_mb()

    def search(nprobe: int):
        return np.asarray(index.search(q, K, nprobe=nprobe)[1]).astype(np.int64)

    prev = os.sched_getaffinity(0)
    omp_threads(1)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(1.5)
    search(8)
    pts = []
    for nprobe in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512):
        if nprobe > nlist:
            break
        dt, ids = timed(lambda: search(nprobe), repeats=1)
        r = float(recall(ids, gt))
        pts.append(dict(p=dict(nprobe=nprobe), r=r, us=dt / len(q) * 1e6))
        if r >= 0.993 or (len(pts) > 3 and r - pts[-4]["r"] < 0.0005):
            break
    results = {}
    for target in TARGETS:
        ok = [x for x in pts if x["r"] >= target]
        if not ok:
            continue
        nprobe = min(ok, key=lambda x: x["us"])["p"]["nprobe"]
        dt, ids = timed(lambda: search(nprobe), repeats=3)
        results[f"{target:.2f}"] = dict(p=dict(nprobe=nprobe), r=float(recall(ids, gt)), us=dt / len(q) * 1e6)
    os.sched_setaffinity(0, prev)
    omp_threads(threads)
    for b in results.values():
        dt_mt, _ = timed(lambda: search(b["p"]["nprobe"]), repeats=3)
        b["qps"] = len(q) / dt_mt

    post_rss_mb, _ = proc_mem_mb()
    return dict(
        method=method, label=label, spec=f"nlist={nlist} code_bits={code_bits}",
        dataset=dataset, n=n, build_s=build_s, **mem, query_rss_mb=max(query_rss_mb, post_rss_mb),
        index_mb=(None if library else index.storage_bytes / 2**20), max_recall=max(x["r"] for x in pts), targets=results,
    )


def worker_annoy(dataset: str, n: int, threads: int) -> dict:
    from annoy import AnnoyIndex

    base, q, gt, cfg = load_for_method(dataset, "annoy", n)
    dim, metric = cfg["raw_dim"], cfg["metric"]
    stage_s = {}

    def build():
        t0 = time.perf_counter()
        index = AnnoyIndex(dim, metric)
        for i in range(len(base)):
            index.add_item(i, base[i])
        stage_s["add"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        index.build(ANNOY_TREES, n_jobs=threads)
        stage_s["tree"] = time.perf_counter() - t1
        return index

    idx, build_s, mem = measured_build(build, base)
    t_add, t_tree = stage_s["add"], stage_s["tree"]

    del base
    release_heap()

    q_list = [q[i] for i in range(len(q))]
    idx.get_nns_by_vector(q_list[0], K, search_k=500)
    query_rss_mb, _ = proc_mem_mb()

    def search_1thr(sk: int):
        return np.array([idx.get_nns_by_vector(v, K, search_k=sk) for v in q_list], dtype=np.int64)

    search_ks = (100, 200, 400, 800, 1500, 3000, 6000, 12000, 25000, 50000, 100000, 200000)
    prev = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {BENCH_CORE})
    time.sleep(1.5)
    search_1thr(search_ks[0])

    pts = []
    for sk in search_ks:
        dt, ids = timed(lambda: search_1thr(sk), repeats=1)
        r = float(recall(ids, gt))
        us = dt / len(q_list) * 1e6
        pts.append(dict(p=dict(search_k=sk), r=r, us=us))
        if r >= 0.993 or dt > 12.0:
            break

    results = {}
    for target in TARGETS:
        ok = sorted([x for x in pts if x["r"] >= target], key=lambda x: x["us"])[:1]
        if not ok:
            continue
        sk = ok[0]["p"]["search_k"]
        reps = 1 if ok[0]["us"] > 5000 else 3
        dt, ids = timed(lambda: search_1thr(sk), repeats=reps)
        results[f"{target:.2f}"] = dict(p=dict(search_k=sk), r=float(recall(ids, gt)), us=dt / len(q_list) * 1e6)
    os.sched_setaffinity(0, prev)

    chunks = [q_list[i::threads] for i in range(threads)]
    for key, b in results.items():
        sk = b["p"]["search_k"]
        reps = 1 if b["us"] > 5000 else 3

        def run_mt():
            with ThreadPoolExecutor(max_workers=threads) as ex:
                list(ex.map(lambda qs: [idx.get_nns_by_vector(v, K, search_k=sk) for v in qs], chunks))

        dt_mt, _ = timed(run_mt, repeats=reps)
        b["qps"] = len(q_list) / dt_mt

    post_rss_mb, _ = proc_mem_mb()
    return dict(
        method="annoy",
        label=f"Annoy ({ANNOY_TREES} trees)",
        dataset=dataset,
        n=n,
        build_s=build_s,
        add_s=t_add,
        tree_s=t_tree,
        **mem,
        query_rss_mb=max(query_rss_mb, post_rss_mb),
        max_recall=max(x["r"] for x in pts),
        targets=results,
    )


def print_summary(dataset: str, n: int, records: list[dict], threads: int) -> None:
    tag = f"{n//1000}k" if n > 0 else "full"
    print(f"\n================ {dataset.upper()} ({tag}) FAIR ISOLATED COMPARISON ({threads} thr) ================", flush=True)
    for target in TARGETS:
        tk = f"{target:.2f}"
        print(f"\n### Recall@10 >= {tk}", flush=True)
        print(f"| {'Method':<30} | {'Build (s)':>9} | {'Input':>9} | {'+Build':>9} | {'Peak RAM':>10} | {'Query RAM':>10} | {'1-thr (us)':>10} | {f'{threads}-thr QPS':>10} | {'Recall':>7} |", flush=True)
        print(f"|{'-'*32}|{'-'*11}|{'-'*11}|{'-'*11}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*9}|", flush=True)
        for rec in records:
            b_s = f"{rec['build_s']:.2f}"
            pk = f"{rec['build_peak_mb']:6.0f} MB"
            inp = f"{rec['input_mb']:5.0f} MB"
            extra = f"{rec['build_extra_mb']:5.0f} MB"
            qr = f"{rec['query_rss_mb']:6.0f} MB"
            t = rec["targets"].get(tk)
            if t is None:
                print(f"| {rec['label']:<30} | {b_s:>9} | {inp:>9} | {extra:>9} | {pk:>10} | {qr:>10} | {'N/R':>10} | {'N/R':>10} | {rec['max_recall']:7.4f} |", flush=True)
            else:
                print(f"| {rec['label']:<30} | {b_s:>9} | {inp:>9} | {extra:>9} | {pk:>10} | {qr:>10} | {t['us']:10.1f} | {t['qps']:10.0f} | {t['r']:7.4f} |", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("dbpedia", "sift", "glove"))
    ap.add_argument("--n", type=int, default=100_000, help="Subset size (0 = full dataset)")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--hh", default="{}", help="JSON build_router overrides for the hyperhull worker")
    ap.add_argument("--tag", default="", help="Suffix of the result file names")
    ap.add_argument("--worker", default=None, help="Internal: run single method in this process")
    ap.add_argument("--out", default=None, help="Internal: JSON output path for worker")
    args = ap.parse_args()

    if args.worker is not None:
        m = args.worker
        if m == "hyperhull":
            rec = worker_hyperhull(args.dataset, args.n, args.threads, json.loads(args.hh))
        elif m.startswith("faiss_"):
            rec = worker_faiss(args.dataset, m, args.n, args.threads)
        elif m.startswith("tieredq_"):
            rec = worker_tieredq(args.dataset, m, args.n, args.threads)
        elif m.startswith(("ivftq_", "tqivf_")):
            rec = worker_ivftq(args.dataset, m, args.n, args.threads)
        elif m == "annoy":
            rec = worker_annoy(args.dataset, args.n, args.threads)
        else:
            raise ValueError(f"unknown method: {m}")
        Path(args.out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ensure_subset_gt(args.dataset, args.n)
    tag = f"{args.n//1000}k" if args.n > 0 else "full"
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    records = []
    for i, m in enumerate(methods):
        if i > 0:
            time.sleep(3.0)
        suffix = f"_{args.tag}" if args.tag else ""
        out_path = CACHE_DIR / f"fair_{args.dataset}_{tag}_{m}{suffix}.json"
        print(f"Running isolated worker: dataset={args.dataset} ({tag}) method={m} ...", flush=True)
        cmd = [TIEREDQ_PYTHON if m.startswith(("tieredq_", "tqivf_")) else sys.executable, __file__, args.dataset, "--n", str(args.n), "--worker", m, "--out", str(out_path), "--threads", str(args.threads), "--hh", args.hh]
        # TieredQ parallelises with its own OpenMP loops; nested OpenBLAS threads oversubscribe (SIFT-100k 1-thr 391 -> 292 us)
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"} if m.startswith(("tieredq_", "ivftq_", "tqivf_")) else None
        subprocess.run(cmd, check=True, env=env)
        rec = json.loads(out_path.read_text(encoding="utf-8"))
        records.append(rec)
        t95 = rec["targets"].get("0.95")
        t99 = rec["targets"].get("0.99")
        s95 = f"{t95['us']:.1f}us/{t95['qps']:.0f}qps" if t95 else "N/R"
        s99 = f"{t99['us']:.1f}us/{t99['qps']:.0f}qps" if t99 else "N/R"
        print(f"  done {rec['label']}: build={rec['build_s']:.2f}s input={rec['input_mb']:.0f}MB +build={rec['build_extra_mb']:.0f}MB peak={rec['build_peak_mb']:.0f}MB "
              f"query_ram={rec['query_rss_mb']:.0f}MB | R95={s95} | R99={s99}", flush=True)

    summary_path = CACHE_DIR / f"fair_{args.dataset}_{tag}_all{suffix}.json"
    summary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print_summary(args.dataset, args.n, records, args.threads)


if __name__ == "__main__":
    main()
