"""Exp 6: zero-dot hull metadata: per-list scalars that predict the true list min from d_l.

Exp 5: once summary dots are paid for, every partition-based hull is a finer two-level IVF. What
remains free is metadata folded into the score of a centroid the router already computes. For list l
  min_{x∈l} |q-x|² = d_l² + |x-c_l|² - 2<q-c_l, x-c_l>,  and the extreme projection grows ∝ d_l,
so model  est_l(q) = d_l² + a_l - 2·b_l·d_l   (2 floats per list, d_l = |q - c_l|).
(a, b) are fit by ridge regression (shrunk to the global fit) on pairs (q, l) with oracle_l(q) ≤
NEAR·kth(q), the pairs that decide the ranking. Fit sources:
  query-log  train queries 0..499 (upper bound for a learned router)
  pseudo     1000 base rows as queries, own list excluded (build time only, no queries)
Compared at list level against centroid + β·r² (tuned) and the oracle, for L = 64 and 256.
Usage: exp6_free_scalars.py [dataset ...]
"""
from __future__ import annotations

import sys

import numpy as np
from common import N_TRAIN, fmt, load, needed, sq_dists, truth, tune, build_ivf

GRID_B = (-0.25, 0.0, 0.25, 0.5, 1.0)
NEAR = 1.5
N_PSEUDO = 1000
RIDGE_GRID = (1.0, 10.0, 100.0)


def fit_scalars(d: np.ndarray, oracle: np.ndarray, kth: np.ndarray, ridge: float, exclude=None):
    """Per-list (a, b) for oracle - d² ≈ a - 2b·sqrt(d²), ridge-shrunk to the global fit."""
    near = oracle <= NEAR * kth[:, None]
    if exclude is not None:
        near[np.arange(len(d)), exclude] = False
    root = np.sqrt(d)
    y = oracle - d
    X = np.stack([np.ones_like(root), -2.0 * root], axis=-1)  # (Q, L, 2)
    xs, ys = X[near], y[near]
    glob = np.linalg.lstsq(xs, ys, rcond=None)[0]
    L = d.shape[1]
    coef = np.tile(glob, (L, 1))
    for l in range(L):
        sel = near[:, l]
        if sel.sum() < 2:
            continue
        Xl, yl = X[sel, l], y[sel, l]
        A = Xl.T @ Xl + ridge * np.eye(2)
        coef[l] = np.linalg.solve(A, Xl.T @ yl + ridge * glob)
    return coef[:, 0], coef[:, 1], glob


def score(d: np.ndarray, a, b) -> np.ndarray:
    return d + a[None] - 2.0 * b[None] * np.sqrt(d)


def run(name: str, L: int) -> None:
    base, queries = load(name)
    ivf = build_ivf(base, L)
    tr = truth(queries, ivf)
    sizes = ivf.sizes
    test = slice(N_TRAIN, None)
    cd = sq_dists(queries, ivf.centroids)
    cd[:, sizes == 0] = np.inf
    b0 = tune(lambda b: cd + b * ivf.rms2[None], GRID_B, tr, sizes)
    print(f"\n=== {name.upper()} L={L} ({sizes.mean():.0f} rows/list) ===")
    print(f"  {'oracle':<30} {fmt(needed(tr.oracle[test], tr.gt_cells[test], sizes))}")
    print(f"  {f'centroid +{b0}r²':<30} {fmt(needed((cd + b0 * ivf.rms2[None])[test], tr.gt_cells[test], sizes))}")

    rng = np.random.default_rng(0)
    pick = rng.choice(len(base), N_PSEUDO, replace=False)
    pseudo = ivf.vectors[pick]
    pd = sq_dists(pseudo, ivf.centroids)
    pd[:, sizes == 0] = np.inf
    ptr = truth(pseudo, ivf)
    # own row is its own 0-distance neighbour: use the (K+1)-th via oracle of other lists only
    sources = {
        "query-log": (cd[:N_TRAIN], tr.oracle[:N_TRAIN], tr.kth[:N_TRAIN], None),
        "pseudo": (pd, ptr.oracle, np.sort(sq_dists(pseudo, ivf.vectors), axis=1)[:, 10], ivf.cell[pick]),
    }
    for src, (d, orc, kth, excl) in sources.items():
        fin = np.isfinite(d).all(0)
        for ridge in RIDGE_GRID:
            a, b, glob = fit_scalars(np.where(fin, d, 1.0), orc, kth, ridge, excl)
            sc = score(cd, a, b)
            sc[:, ~fin] = np.inf
            train_cost = needed(sc[:N_TRAIN], tr.gt_cells[:N_TRAIN], sizes)[0.99][1]
            ga = score(cd, np.full(L, glob[0]), np.full(L, glob[1]))
            print(
                f"  {f'{src} ridge={ridge:g}':<30} {fmt(needed(sc[test], tr.gt_cells[test], sizes))}"
                f"   (train R99 {train_cost * 100:.1f}%v | global a,b only: R99 {needed(ga[test], tr.gt_cells[test], sizes)[0.99][1] * 100:.1f}%v)",
                flush=True,
            )


if __name__ == "__main__":
    for ds in sys.argv[1:] or ("dbpedia", "sift", "glove"):
        for L in (64, 256):
            run(ds, L)
