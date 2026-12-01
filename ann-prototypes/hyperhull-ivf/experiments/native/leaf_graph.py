"""P2 prototype: k-NN graph from exact brute force inside overlapping coarse leaves (PiPNN-style), no per-row search.

Leaves: k-means with `lists` centroids on the base; every row joins its `spill` nearest leaves. Each leaf gets an
exact (k+1)-NN self-join (faiss.knn: BLAS-blocked GEMM + heap select). Per row the candidates of its leaves are merged,
reverse edges added (c gets r if r picked c), and the best `k` kept. The graph is installed into a graph_k=0 HyperHull
router (set_graph, stored-row space) and compared with the router's own self-search graph:
  graph recall@16 against exact k-NN on 2,000 sampled rows, build seconds, and query recall / µs at bench_fair's
  chosen graph configs (tag `scale`) for the same index.
Usage: uv run python experiments/native/leaf_graph.py sift|glove [--n 1000000] [--lists 1024,2048] [--spill 1,2,3]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import faiss
import numpy as np

from bench_fair import BENCH_CORE, CACHE_DIR, GRAPH_K, K, load_for_method, recall, release_heap
from profile_stages import build

PROBE_ROWS = 2000


def leaf_graph(x: np.ndarray, lists: int, spill: int, k: int, seed: int = 42) -> tuple[np.ndarray, dict]:
    """(n, k) int64 neighbour ids (original row space) and stage seconds."""
    n, d = x.shape
    t = {}
    t0 = time.perf_counter()
    km = faiss.Kmeans(d, lists, niter=10, seed=seed, max_points_per_centroid=64, verbose=False)
    km.train(x)
    _, assign = km.index.search(x, spill)
    t["kmeans_assign"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    leaf_of = assign.ravel()
    row_of = np.repeat(np.arange(n), spill)
    order = np.argsort(leaf_of, kind="stable")
    rows_sorted = row_of[order]
    bounds = np.searchsorted(leaf_of[order], np.arange(lists + 1))
    width = spill * k
    cand_id = np.full((n, width), -1, dtype=np.int32)
    cand_d = np.full((n, width), np.inf, dtype=np.float32)
    slot = np.zeros(n, dtype=np.int64)  # next free candidate block per row
    for leaf in range(lists):
        members = rows_sorted[bounds[leaf] : bounds[leaf + 1]]
        if len(members) < 2:
            continue
        xl = np.ascontiguousarray(x[members])
        kk = min(k + 1, len(members))
        dist, idx = faiss.knn(xl, xl, kk)
        nb = members[idx[:, 1:]]  # drop self (rank 0)
        s = slot[members]
        cols = s[:, None] * k + np.arange(kk - 1)[None, :]
        cand_id[members[:, None], cols] = nb
        cand_d[members[:, None], cols] = dist[:, 1:]
        slot[members] += 1
    t["leaf_knn"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    graph = merge_with_reverse(cand_id, cand_d, k)
    t["merge_reverse"] = time.perf_counter() - t0
    return graph, t


def merge_with_reverse(cand_id: np.ndarray, cand_d: np.ndarray, k: int) -> np.ndarray:
    """Per-row best k unique forward candidates, plus reverse edges -> best k unique neighbours per row."""
    n = len(cand_id)
    by_id = np.argsort(cand_id, axis=1)
    ids = np.take_along_axis(cand_id, by_id, axis=1)
    dist = np.take_along_axis(cand_d, by_id, axis=1)
    dist[:, 1:][ids[:, 1:] == ids[:, :-1]] = np.inf
    dist[ids < 0] = np.inf
    best = np.argsort(dist, axis=1)[:, :k]
    fwd_id = np.take_along_axis(ids, best, axis=1).astype(np.int32)
    fwd_d = np.take_along_axis(dist, best, axis=1)
    src = np.repeat(np.arange(n, dtype=np.int32), k)
    dst, dd = fwd_id.ravel(), fwd_d.ravel()
    ok = np.isfinite(dd)
    src, dst, dd = src[ok], dst[ok], dd[ok]
    all_src, all_dst, all_d = np.concatenate([src, dst]), np.concatenate([dst, src]), np.concatenate([dd, dd])
    del src, dst, dd
    _, first = np.unique(all_src.astype(np.int64) * n + all_dst, return_index=True)
    all_src, all_dst, all_d = all_src[first], all_dst[first], all_d[first]
    order = np.lexsort((all_dst, all_d, all_src))
    s_, t_ = all_src[order], all_dst[order]
    start = np.searchsorted(s_, np.arange(n))
    rank = np.arange(len(s_)) - start[s_]
    sel = rank < k
    graph = np.full((n, k), -1, dtype=np.int64)
    graph[s_[sel], rank[sel]] = t_[sel]
    return graph


def graph_recall(graph: np.ndarray, x: np.ndarray, rows: np.ndarray, k: int) -> float:
    _, exact = faiss.knn(np.ascontiguousarray(x[rows]), x, k + 1)
    hits = [len(set(graph[i][graph[i] >= 0]) & set(e[1:])) for i, e in zip(rows, exact)]
    return float(np.mean(hits)) / k


def to_stored(graph: np.ndarray, stored_ids: np.ndarray) -> np.ndarray:
    pos_of = np.empty(len(stored_ids), dtype=np.int64)
    pos_of[stored_ids] = np.arange(len(stored_ids))
    g = graph[stored_ids]
    out = np.where(g >= 0, pos_of[np.maximum(g, 0)], pos_of[stored_ids][:, None])  # pad with self
    return np.ascontiguousarray(out, dtype=np.uint32)


def eval_configs(router, q, gt, configs: dict) -> dict:
    out = {}
    for target, p in configs.items():
        best = None
        for _ in range(3):
            t0 = time.perf_counter()
            _, ids, _ = router.search(q, K, n_threads=1, **p)
            us = (time.perf_counter() - t0) / len(q) * 1e6
            best = us if best is None else min(best, us)
        out[target] = (float(recall(ids, gt)), best)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--lists", default="1024,2048")
    ap.add_argument("--spill", default="1,2,3")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    faiss.omp_set_num_threads(args.threads)
    tag_n = f"{args.n // 1000}k"

    base, _, _, _ = load_for_method(args.dataset, "faiss", args.n)  # fp32, unpadded (GloVe normalized)
    rng = np.random.default_rng(0)
    probe = rng.choice(len(base), PROBE_ROWS, replace=False)
    router, st, q, gt = build(args.dataset, args.n, args.threads)
    stored = np.asarray(router.stored_ids(), dtype=np.int64)
    configs = {t: b["p"] for t, b in json.loads(
        (CACHE_DIR / f"fair_{args.dataset}_{tag_n}_hyperhull_scale.json").read_text())["targets"].items()}

    self_graph = stored[np.asarray(router.graph(), dtype=np.int64)][np.argsort(stored)]
    self_gr = graph_recall(self_graph, base, probe, GRAPH_K)
    del self_graph
    os.sched_setaffinity(0, {BENCH_CORE})
    self_q = eval_configs(router, q, gt, configs)
    os.sched_setaffinity(0, set(range(args.threads)))
    print(f"{args.dataset} {tag_n}: self-search graph {float(st['graph_s']):.1f} s, graph R@16 {self_gr:.3f}; query R@10/µs "
          + "  ".join(f"R{t}: {r:.4f}/{us:.0f}" for t, (r, us) in self_q.items()), flush=True)

    for lists in map(int, args.lists.split(",")):
        for spill in map(int, args.spill.split(",")):
            graph, t = leaf_graph(base, lists, spill, GRAPH_K)
            gr = graph_recall(graph, base, probe, GRAPH_K)
            router.set_graph(to_stored(graph, stored))
            os.sched_setaffinity(0, {BENCH_CORE})
            res = eval_configs(router, q, gt, configs)
            os.sched_setaffinity(0, set(range(args.threads)))
            total = sum(t.values())
            print(f"  leaves={lists:<5} spill={spill}  build {total:5.1f} s ("
                  + " ".join(f"{k}={v:.1f}" for k, v in t.items()) + f")  graph R@16 {gr:.3f}  query "
                  + "  ".join(f"R{tg}: {r:.4f}/{us:.0f}" for tg, (r, us) in res.items()), flush=True)
            release_heap()


if __name__ == "__main__":
    main()
