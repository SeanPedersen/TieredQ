"""Exp 4: equal-budget hull partitions + facets conditioned on the query's nearest lists.

Exp 3: facet offsets are ~orthogonal to every centroid difference, so "free" facet scores fall back
to centroid ranking. The facet *means* carry the signal. Two questions here:

A) Equal budget. With m summary vectors per list, does the way members are split matter?
     kmeans       sub-k-means (minimizes variance)
     facet top-m  m-1 largest 2nd-centroid facets + one rest group
     cone         spherical k-means on residual directions (x - c)/|x - c|
     facet-seeded k-means initialised with the m largest facet means
   Scored by exact group mean + β·r_g² (β tuned on train), list level and group (sub-list) level.

B) Conditioned facets. A query that is relevant to list l but not nearest to it is, by construction,
   nearer some other centroid a, so it approaches l from a's side: only facets (l, a) with a among
   q's T nearest centroids are evaluated (sparse reverse adjacency a -> facets facing a).
   score_l = min(|q - c_l|² + β r_l², min_{a ∈ top_T(q)} |q - m_{l,a}|² + β' r²).
Usage: exp4_budget_partitions.py [dataset ...] [--lists L]
"""
from __future__ import annotations

import sys

import faiss
import numpy as np
from common import N_TRAIN, Ivf, build_ivf, fmt, load, needed, sq_dists, truth, tune

GRID_B = (-0.25, 0.0, 0.25, 0.5, 1.0)


def kmeans_labels(x: np.ndarray, m: int, init: np.ndarray | None = None, spherical=False, seed=0) -> np.ndarray:
    if len(x) <= m:
        return np.arange(len(x))
    km = faiss.Kmeans(x.shape[1], m, niter=15, seed=seed, spherical=spherical, min_points_per_centroid=1, verbose=False)
    km.train(x, init_centroids=init)
    return sq_dists(x, km.centroids).argmin(1) if not spherical else (x @ km.centroids.T).argmax(1)


def partition(ivf: Ivf, m: int, kind: str) -> np.ndarray:
    """Group label (0..m-1) of every row inside its list."""
    labels = np.zeros(len(ivf.vectors), dtype=np.int64)
    for l in range(ivf.n_lists):
        a, b = ivf.offsets[l], ivf.offsets[l + 1]
        x = ivf.vectors[a:b]
        if len(x) == 0:
            continue
        nbr = ivf.second[a:b]
        uniq, inv, cnt = np.unique(nbr, return_inverse=True, return_counts=True)
        top = np.argsort(-cnt, kind="stable")[: m - 1] if m > 1 else []
        if kind == "kmeans":
            labels[a:b] = kmeans_labels(x, m)
        elif kind == "facet":
            rank = np.full(len(uniq), m - 1)
            rank[top] = np.arange(len(top))
            labels[a:b] = rank[inv]
        elif kind == "cone":
            r = x - ivf.centroids[l]
            labels[a:b] = kmeans_labels(r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12), m, spherical=True)
        elif kind == "seeded":
            seeds = [x[inv == t].mean(0) for t in np.argsort(-cnt, kind="stable")[:m]]
            if len(seeds) < m or len(x) <= m:
                labels[a:b] = kmeans_labels(x, m)
            else:
                labels[a:b] = kmeans_labels(x, m, init=np.stack(seeds).astype(np.float32))
    return labels


def groups(ivf: Ivf, labels: np.ndarray, width: int):
    key = ivf.cell.astype(np.int64) * width + labels
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    means = np.zeros((len(uniq), ivf.vectors.shape[1]), dtype=np.float32)
    np.add.at(means, inv, ivf.vectors)
    means /= cnt[:, None]
    rms2 = (np.bincount(inv, ((ivf.vectors - means[inv]) ** 2).sum(1)) / cnt).astype(np.float32)
    return uniq // width, uniq % width, inv, cnt, means, rms2


def to_lists(gs: np.ndarray, owner: np.ndarray, L: int) -> np.ndarray:
    out = np.full((len(gs), L), np.inf, dtype=np.float32)
    np.minimum.at(out.T, owner, gs.T)
    return out


def run(name: str, L: int) -> None:
    base, queries = load(name)
    ivf = build_ivf(base, L)
    tr = truth(queries, ivf)
    sizes = ivf.sizes
    test = slice(N_TRAIN, None)
    cd = sq_dists(queries, ivf.centroids)
    cd[:, sizes == 0] = np.inf
    b0 = tune(lambda b: cd + b * ivf.rms2[None], GRID_B, tr, sizes)
    cen = cd + b0 * ivf.rms2[None]
    print(f"\n=== {name.upper()} D={base.shape[1]} L={L} ({sizes.mean():.0f} rows/list) ===")
    print(f"  {'oracle':<34} list: {fmt(needed(tr.oracle[test], tr.gt_cells[test], sizes))}")
    print(f"  {f'centroid +{b0}r²':<34} list: {fmt(needed(cen[test], tr.gt_cells[test], sizes))}", flush=True)

    print("  A) equal budget m groups/list: list level | group level (scan groups only)")
    for m in (4, 8, 16):
        for kind in ("kmeans", "facet", "cone", "seeded"):
            owner, _, inv, cnt, means, rms2 = groups(ivf, partition(ivf, m, kind), m)
            dg = sq_dists(queries, means)
            b = tune(lambda b: to_lists(dg + b * rms2[None], owner, L), GRID_B, tr, sizes)
            sc = dg + b * rms2[None]
            ll = needed(to_lists(sc, owner, L)[test], tr.gt_cells[test], sizes)
            gl = needed(sc[test], inv[tr.gt_rows][test], cnt)
            print(f"   m={m:<2} {kind:<7} β={b:<5} {fmt(ll)} | R99 {gl[0.99][1] * 100:5.1f}%v (R95 {gl[0.95][1] * 100:4.1f}%v)", flush=True)

    print("  B) all facets, conditioned on q's T nearest centroids (dots = facet distances / query)")
    owner, nbr, inv, cnt, means, rms2 = groups(ivf, ivf.second.astype(np.int64), L)
    dg = sq_dists(queries, means)
    order = np.argsort(cd, axis=1)
    for T in (1, 2, 4, 8, 16, L):
        top = order[:, :T]
        mask = np.zeros((len(queries), L), dtype=bool)
        mask[np.arange(len(queries))[:, None], top] = True
        allowed = mask[:, nbr]  # (Q, G)

        def score(b, allowed=allowed):
            return np.minimum(cen, to_lists(np.where(allowed, dg + b * rms2[None], np.inf), owner, L))

        b = tune(score, GRID_B, tr, sizes)
        dots = allowed[test].sum(1).mean()
        print(f"   T={T:<4} β={b:<5} {fmt(needed(score(b)[test], tr.gt_cells[test], sizes))}  [+{dots:.0f} facet dots, {len(means)} facets]", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    L = 256
    if "--lists" in args:
        i = args.index("--lists")
        L, args = int(args[i + 1]), args[:i] + args[i + 2 :]
    for ds in args or ("dbpedia", "sift", "glove"):
        run(ds, L)
