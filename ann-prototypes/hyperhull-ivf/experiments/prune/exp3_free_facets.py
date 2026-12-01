"""Exp 3: zero-dot-product facet hulls ("Voronoi facets" scored from centroid distances alone).

Facet g = (list l, neighbour j): members of l whose 2nd-nearest centroid is j. Exp 2: exact facet
means rank lists 20-40% better than centroid+β·r² at R≥0.99. Here each facet mean m_g is written in
the centroid dictionary: m_g ≈ c_l + Σ_i α_i (c_{a_i} - c_l) + e_g (e_g ⟂ atoms, a_1 = j, more atoms
by OMP over the 32 centroids nearest c_l). Since <q - c_l, c_a - c_l> = (d_l² + |c_a - c_l|² - d_a²)/2,
  est_g = d_l² - Σ α_i (d_l² + D_{l,a_i} - d_{a_i}²) + |Σ α_i v_i|² + γ·|e_g|² + β·r_g²
needs only the L centroid distances the router already computes: s+3 scalars per facet, ~3s flops.

Reported at two granularities:
  list level  : rank lists by min over their facets, scan whole lists
  facet level : facets stored contiguously as sub-lists, rank and scan facets only
Usage: exp3_free_facets.py [dataset ...] [--lists L]
"""
from __future__ import annotations

import sys

import numpy as np
from common import N_TRAIN, Ivf, Truth, build_ivf, fmt, load, needed, sq_dists, truth, tune

GRID_B = (-0.25, 0.0, 0.25, 0.5, 1.0)
GRID_G = (0.0, 0.25, 0.5, 1.0)
ATOM_POOL = 32


class Facets:
    """Facet groups of an IVF: owner list, neighbour, members, mean, rms²."""

    def __init__(self, ivf: Ivf, labels: np.ndarray):
        L = ivf.n_lists
        key = ivf.cell.astype(np.int64) * L + labels
        self.order = np.argsort(key, kind="stable")  # rows grouped by facet
        uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
        self.owner, self.nbr, self.inv, self.counts = uniq // L, uniq % L, inv, counts
        D = ivf.vectors.shape[1]
        self.means = np.zeros((len(uniq), D), dtype=np.float32)
        np.add.at(self.means, inv, ivf.vectors)
        self.means /= counts[:, None]
        rad2 = ((ivf.vectors - self.means[inv]) ** 2).sum(1)
        self.rms2 = (np.bincount(inv, rad2) / counts).astype(np.float32)

    def __len__(self):
        return len(self.owner)


def dictionary_codes(ivf: Ivf, f: Facets, s: int):
    """OMP over centroid differences: atoms (G, s), alphas (G, s), |Σαv|², |e|²."""
    C = ivf.centroids
    cc = sq_dists(C, C)
    pool = np.argsort(cc, axis=1)[:, 1 : ATOM_POOL + 1]
    G = len(f)
    atoms = np.zeros((G, s), dtype=np.int64)
    alphas = np.zeros((G, s), dtype=np.float32)
    fit2 = np.zeros(G, dtype=np.float32)
    err2 = np.zeros(G, dtype=np.float32)
    for g in range(G):
        l, j = f.owner[g], f.nbr[g]
        target = f.means[g] - C[l]
        chosen = [j]
        cand = [a for a in pool[l] if a != j]
        while True:
            V = C[chosen] - C[l]
            coef, *_ = np.linalg.lstsq(V.T, target, rcond=None)
            resid = target - coef @ V
            if len(chosen) == s or not cand:
                break
            Vc = C[cand] - C[l]
            gain = (Vc @ resid) ** 2 / np.maximum((Vc * Vc).sum(1), 1e-12)
            chosen.append(cand.pop(int(np.argmax(gain))))
        atoms[g, : len(chosen)] = chosen
        alphas[g, : len(chosen)] = coef
        fit = coef @ V
        fit2[g], err2[g] = fit @ fit, resid @ resid
    return atoms, alphas, fit2, err2


def free_estimate(cd: np.ndarray, ivf: Ivf, f: Facets, code, gamma: float, beta: float) -> np.ndarray:
    """(Q, G) facet distance estimates from centroid distances only."""
    atoms, alphas, fit2, err2 = code
    C = ivf.centroids
    dl = cd[:, f.owner]  # (Q, G)
    est = dl + fit2[None] + gamma * err2[None] + beta * f.rms2[None]
    for i in range(atoms.shape[1]):
        a = atoms[:, i]
        Dla = ((C[a] - C[f.owner]) ** 2).sum(1)
        est -= alphas[None, :, i] * (dl + Dla[None] - cd[:, a])
    return est.astype(np.float32)


def to_lists(fs: np.ndarray, f: Facets, L: int) -> np.ndarray:
    out = np.full((len(fs), L), np.inf, dtype=np.float32)
    np.minimum.at(out.T, f.owner, fs.T)
    return out


def facet_level(fs: np.ndarray, f: Facets, ivf: Ivf, tr: Truth) -> dict:
    """Rank facets and scan only them: GT facet of each GT row; sizes = facet sizes."""
    gt_fac = f.inv[tr.gt_rows]
    return needed(fs[N_TRAIN:], gt_fac[N_TRAIN:], f.counts)


def run(name: str, L: int) -> None:
    base, queries = load(name)
    ivf = build_ivf(base, L)
    tr = truth(queries, ivf)
    sizes = ivf.sizes
    cd = sq_dists(queries, ivf.centroids)
    cd[:, sizes == 0] = np.inf
    f = Facets(ivf, ivf.second.astype(np.int64))
    print(f"\n=== {name.upper()} D={base.shape[1]} L={L}: {len(f)} facets ({len(f) / L:.1f}/list, "
          f"mean {f.counts.mean():.1f} rows) ===", flush=True)

    b = tune(lambda b: cd + b * ivf.rms2[None], GRID_B, tr, sizes)
    print("  -- list level (scan whole lists) --")
    print(f"  {'oracle':<40} {fmt(needed(tr.oracle[N_TRAIN:], tr.gt_cells[N_TRAIN:], sizes))}")
    print(f"  {f'centroid + {b}·r²':<40} {fmt(needed((cd + b * ivf.rms2[None])[N_TRAIN:], tr.gt_cells[N_TRAIN:], sizes))}")
    exact = sq_dists(queries, f.means)
    be = tune(lambda b: to_lists(exact + b * f.rms2[None], f, L), GRID_B, tr, sizes)
    ex_l = to_lists(exact + be * f.rms2[None], f, L)
    print(f"  {f'facets exact means + {be}·r²':<40} {fmt(needed(ex_l[N_TRAIN:], tr.gt_cells[N_TRAIN:], sizes))}")
    codes = {}
    for s in (1, 2, 4):
        codes[s] = dictionary_codes(ivf, f, s)
        fit_share = 1 - codes[s][3].sum() / ((f.means - ivf.centroids[f.owner]) ** 2).sum()
        grid = [(g, b) for g in GRID_G for b in GRID_B]
        gb = tune(lambda p: to_lists(free_estimate(cd, ivf, f, codes[s], *p), f, L), grid, tr, sizes)
        fl = to_lists(free_estimate(cd, ivf, f, codes[s], *gb), f, L)
        print(f"  {f'FREE facets s={s} γ={gb[0]} β={gb[1]} (fit {fit_share * 100:.0f}%)':<40} "
              f"{fmt(needed(fl[N_TRAIN:], tr.gt_cells[N_TRAIN:], sizes))}", flush=True)
        codes[s] = (codes[s], gb)

    print("  -- facet level (facets are contiguous sub-lists; scan facets only) --")
    orc_f = np.full((len(queries), len(f)), np.inf, dtype=np.float32)
    d_rows = sq_dists(queries, ivf.vectors)
    np.minimum.at(orc_f.T, f.inv, d_rows.T)
    print(f"  {'facet oracle':<40} {fmt(facet_level(orc_f, f, ivf, tr))}")
    cen_f = cd[:, f.owner] + b * ivf.rms2[f.owner][None]
    print(f"  {'parent centroid (≈ whole list)':<40} {fmt(facet_level(cen_f, f, ivf, tr))}")
    print(f"  {'facet exact means':<40} {fmt(facet_level(exact + be * f.rms2[None], f, ivf, tr))}")
    for s, (code, gb) in codes.items():
        print(f"  {f'FREE facets s={s}':<40} {fmt(facet_level(free_estimate(cd, ivf, f, code, *gb), f, ivf, tr))}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    L = 256
    if "--lists" in args:
        i = args.index("--lists")
        L, args = int(args[i + 1]), args[:i] + args[i + 2 :]
    for ds in args or ("dbpedia", "sift", "glove"):
        run(ds, L)
