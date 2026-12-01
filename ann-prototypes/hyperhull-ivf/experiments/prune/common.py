"""Shared helpers for the list-pruning study: 10k real subsets, flat IVF, ranking metrics.

Data: 10k-row random subsets of ~/data/ann (DBpedia-1536, SIFT-128, GloVe-100 unit) + 1000 real
queries, cached as .cache/exp10k_<name>.npz. Queries 0..499 tune parameters, 500..999 report.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
K = 10
TARGETS = (0.90, 0.95, 0.99)
N_TRAIN = 500


def sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.einsum("ij,ij->i", a, a)[:, None]
    b2 = np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0).astype(np.float32)


@dataclass
class Ivf:
    vectors: np.ndarray  # (N, D) grouped by list
    centroids: np.ndarray  # (L, D) member means
    offsets: np.ndarray  # (L + 1,)
    sizes: np.ndarray  # (L,)
    cell: np.ndarray  # (N,) list of each row
    second: np.ndarray  # (N,) second-nearest centroid of each row
    rms2: np.ndarray  # (L,) mean squared member radius

    @property
    def n_lists(self) -> int:
        return len(self.sizes)


def build_ivf(base: np.ndarray, n_lists: int, seed: int = 42) -> Ivf:
    km = faiss.Kmeans(base.shape[1], n_lists, niter=20, seed=seed, min_points_per_centroid=1, verbose=False)
    km.train(base)
    d2 = sq_dists(base, km.centroids)
    top2 = np.argsort(d2, axis=1)[:, :2]
    order = np.argsort(top2[:, 0], kind="stable")
    vectors, cell, second = base[order], top2[order, 0], top2[order, 1]
    sizes = np.bincount(cell, minlength=n_lists)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    centroids = km.centroids.copy()
    nonempty = sizes > 0
    centroids[nonempty] = np.add.reduceat(vectors, offsets[:-1][nonempty], axis=0) / sizes[nonempty, None]
    rad2 = ((vectors - centroids[cell]) ** 2).sum(1)
    rms2 = np.bincount(cell, rad2, n_lists) / np.maximum(sizes, 1)
    return Ivf(vectors, centroids, offsets, sizes, cell, second, rms2.astype(np.float32))


def list_min(d: np.ndarray, ivf: Ivf) -> np.ndarray:
    """(Q, N) row distances -> (Q, L) min per list (inf for empty lists)."""
    out = np.full((len(d), ivf.n_lists), np.inf, dtype=np.float32)
    nonempty = ivf.sizes > 0
    out[:, nonempty] = np.minimum.reduceat(d, ivf.offsets[:-1][nonempty], axis=1)
    return out


@dataclass
class Truth:
    gt_rows: np.ndarray  # (Q, K)
    gt_cells: np.ndarray  # (Q, K)
    oracle: np.ndarray  # (Q, L) true min distance per list
    kth: np.ndarray  # (Q,)


def truth(queries: np.ndarray, ivf: Ivf) -> Truth:
    d = sq_dists(queries, ivf.vectors)
    gt = np.argpartition(d, K - 1, axis=1)[:, :K]
    kth = np.take_along_axis(d, gt, axis=1).max(1)
    return Truth(gt, ivf.cell[gt], list_min(d, ivf), kth)


def gt_ranks(scores: np.ndarray, gt_cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(scores, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(len(order))[:, None], order] = np.arange(order.shape[1])[None, :]
    return np.take_along_axis(rank, gt_cells, axis=1), order


def needed(scores: np.ndarray, gt_cells: np.ndarray, sizes: np.ndarray) -> dict[float, tuple[int, float]]:
    """Fixed nprobe reaching each mean-recall target, and the mean fraction of vectors scanned there."""
    ranks, order = gt_ranks(scores, gt_cells)
    flat = np.sort(ranks, axis=None)
    cum = np.cumsum(sizes[order], axis=1)
    out = {}
    for t in TARGETS:
        nprobe = min(int(flat[int(np.ceil(t * flat.size)) - 1]) + 1, scores.shape[1])
        out[t] = (nprobe, float(cum[:, nprobe - 1].mean()) / sizes.sum())
    return out


def vec_at(scores, gt_cells, sizes, target=0.99) -> float:
    return needed(scores, gt_cells, sizes)[target][1]


def tune(make, grid, tr: Truth, sizes, target=0.99):
    """Grid parameter minimizing vectors scanned at `target` on the train queries."""
    return min(grid, key=lambda p: vec_at(make(p)[:N_TRAIN], tr.gt_cells[:N_TRAIN], sizes, target))


def fmt(res: dict[float, tuple[int, float]]) -> str:
    return "  ".join(f"R{int(t * 100)} {n:4d}L {v * 100:5.1f}%v" for t, (n, v) in res.items())


def load(name: str):
    d = np.load(CACHE_DIR / f"exp10k_{name}.npz")
    return d["base"].astype(np.float32), d["queries"].astype(np.float32)
