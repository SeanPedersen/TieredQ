"""Exp 8: the k-NN graph as list-pruning metadata.

Exp 2-7: list summaries that compress below member level lose the signal. The k-NN graph is
member-level metadata the router already stores. After scanning the top F0 lists, the graph
neighbours of the best P rows found point at the lists where the remaining neighbours live.

  plain        scan top F lists by centroid + β·r²
  graph-lists  scan top F0, then every list holding ≥ v graph neighbours of the current top P
               (R rounds); whole lists scanned
  graph-rows   scan top F0, then score the graph neighbours of the top P rows (H hops), as the
               native router's expansion does
Cost per query = L routing dots + rows scored (scanned list rows + expanded rows), % of N.
Graph: exact k-NN (k=16) + reverse edges, so this is optimistic versus the router's self-search graph.
Configs picked on train queries (min cost with train recall ≥ target), reported on test.
Usage: exp8_graph_lists.py [dataset ...] [--lists L]
"""
from __future__ import annotations

import itertools
import sys

import numpy as np
from common import K, N_TRAIN, TARGETS, build_ivf, load, sq_dists, truth, tune

GRAPH_K = 16
GRID_B = (0.0, 0.25, 0.5, 1.0)
F0_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
P_GRID = (1, 3, 5, 10, 20)
V_GRID = (1, 2, 3)


def knn_graph(x: np.ndarray, k: int) -> np.ndarray:
    """Exact k-NN plus reverse edges, padded to a fixed width with -1."""
    d = sq_dists(x, x)
    np.fill_diagonal(d, np.inf)
    fwd = np.argpartition(d, k - 1, axis=1)[:, :k]
    adj = [set(r) for r in fwd.tolist()]
    for i, row in enumerate(fwd.tolist()):
        for j in row:
            adj[j].add(i)
    width = max(len(a) for a in adj)
    out = np.full((len(x), width), -1, dtype=np.int64)
    for i, a in enumerate(adj):
        out[i, : len(a)] = sorted(a, key=lambda j: d[i, j])
    return out


class Search:
    """Vectorised search simulation over all queries at once (exact distances, row masks)."""

    def __init__(self, ivf, d: np.ndarray, order: np.ndarray, graph: np.ndarray, gt_rows: np.ndarray):
        self.ivf, self.d, self.order, self.graph = ivf, d, order, graph
        self.q = np.arange(len(d))[:, None]
        self.gt = np.zeros(d.shape, dtype=bool)
        self.gt[self.q, gt_rows] = True

    def lists_mask(self, f: int) -> np.ndarray:
        m = np.zeros((len(self.d), self.ivf.n_lists), dtype=bool)
        m[self.q, self.order[:, :f]] = True
        return m

    def top_rows(self, rows: np.ndarray, p: int) -> np.ndarray:
        return np.argpartition(np.where(rows, self.d, np.inf), p - 1, axis=1)[:, :p]

    def neighbours(self, seeds: np.ndarray) -> np.ndarray:
        nb = self.graph[seeds].reshape(len(seeds), -1)
        return nb

    def result(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-query recall@K (GT rows touched) and rows scored."""
        return (rows & self.gt).sum(1) / K, rows.sum(1)

    def plain(self, f):
        lists = self.lists_mask(f)
        return self.result(lists[:, self.ivf.cell])

    def graph_lists(self, f0, p, v, rounds):
        lists = self.lists_mask(f0)
        for _ in range(rounds):
            rows = lists[:, self.ivf.cell]
            nb = self.neighbours(self.top_rows(rows, p))
            votes = np.zeros(lists.shape, dtype=np.int32)
            valid = nb >= 0
            np.add.at(votes, (np.broadcast_to(self.q, nb.shape)[valid], self.ivf.cell[nb[valid]]), 1)
            lists |= votes >= v
        return self.result(lists[:, self.ivf.cell])

    def graph_rows(self, f0, p, hops):
        rows = self.lists_mask(f0)[:, self.ivf.cell]
        for _ in range(hops):
            nb = self.neighbours(self.top_rows(rows, p))
            valid = nb >= 0
            rows = rows.copy()
            rows[np.broadcast_to(self.q, nb.shape)[valid], nb[valid]] = True
        return self.result(rows)


def pick(results: dict, n_rows: int, L: int) -> dict:
    """Per target: config with min train cost reaching train recall ≥ target, scored on test."""
    tr, te = slice(None, N_TRAIN), slice(N_TRAIN, None)
    out = {}
    for t in TARGETS:
        ok = [(c[tr].mean(), cfg) for cfg, (r, c) in results.items() if r[tr].mean() >= t]
        if not ok:
            continue
        _, cfg = min(ok)
        r, c = results[cfg]
        out[t] = (r[te].mean(), (c[te].mean() + L) / n_rows, cfg)
    return out


def run(name: str, L: int) -> None:
    base, queries = load(name)
    ivf = build_ivf(base, L)
    tr = truth(queries, ivf)
    cd = sq_dists(queries, ivf.centroids)
    cd[:, ivf.sizes == 0] = np.inf
    b = tune(lambda b: cd + b * ivf.rms2[None], GRID_B, tr, ivf.sizes)
    order = np.argsort(cd + b * ivf.rms2[None], axis=1)
    graph = knn_graph(ivf.vectors, GRAPH_K)
    s = Search(ivf, sq_dists(queries, ivf.vectors), order, graph, tr.gt_rows)
    f_grid = [f for f in F0_GRID if f <= L] + ([L] if L not in F0_GRID else [])
    methods = {
        "plain": {(f,): s.plain(f) for f in f_grid},
        "graph-lists": {
            (f, p, v, r): s.graph_lists(f, p, v, r)
            for f, p, v, r in itertools.product(f_grid, P_GRID, V_GRID, (1, 2))
        },
        "graph-rows": {(f, p, h): s.graph_rows(f, p, h) for f, p, h in itertools.product(f_grid, P_GRID, (1, 2))},
    }
    print(f"\n=== {name.upper()} L={L} ({ivf.sizes.mean():.0f} rows/list, graph deg {(graph >= 0).sum(1).mean():.1f}) "
          f"cost = (L + rows scored) / N, test recall in () ===")
    for m, res in methods.items():
        chosen = pick(res, len(base), L)
        cells = "  ".join(f"R{int(t * 100)} {c * 100:5.1f}% ({r:.3f}) {cfg}" for t, (r, c, cfg) in chosen.items())
        print(f"  {m:<12} {cells}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    lists = (64, 256)
    if "--lists" in args:
        i = args.index("--lists")
        lists, args = (int(args[i + 1]),), args[:i] + args[i + 2 :]
    for ds in args or ("sift", "dbpedia", "glove"):
        for L in lists:
            run(ds, L)
