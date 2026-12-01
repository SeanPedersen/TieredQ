"""Exp 5: fair cost frontier. Do hull summaries beat simply using more centroids?

Exp 2-4 compared hull scores at a fixed L while ignoring the dot products the summaries cost. A list
split into m groups that are scanned separately is a two-level IVF, so the baseline is a flat IVF at
every L, with cost = routing dots + rows scanned (both as % of N).

Methods (each tuned on train queries; the best config per recall target is reported on test):
  flat         flat IVF, L in L_GRID, centroid + β·r²
  2lvl-<kind>  L lists × m groups (kind = kmeans | cone | facet). Score all L centroids, then the
               groups of the top-T lists (T·m dots), and scan groups in order of mean + β·r_g²
  facet-rev    facets (l, j) = members of l whose 2nd centroid is j. Score facets whose owner OR
               facing neighbour is in q's top-T centroids (the boundary of far lists facing q's cells)
Usage: exp5_fair_frontier.py [dataset ...]
"""
from __future__ import annotations

import sys
import time

import numpy as np
from common import N_TRAIN, TARGETS, build_ivf, load, sq_dists, truth
from exp4_budget_partitions import groups, partition

L_GRID = (16, 32, 64, 128, 256, 512, 1024)
TWO_LEVEL_L = (16, 32, 64, 128)
TWO_LEVEL_M = (4, 8, 16)
T_GRID = (1, 2, 4, 8, 16, 32, 64)
GRID_B = (0.0, 0.25, 0.5, 1.0)
UNREACHABLE = np.inf


def unit_cost(scores: np.ndarray, gt_units: np.ndarray, unit_sizes: np.ndarray, target: float) -> float:
    """Mean rows scanned (fixed nprobe over finite-score units) to reach `target` mean recall, or inf."""
    order = np.argsort(scores, axis=1, kind="stable")
    rank = np.empty_like(order)
    rank[np.arange(len(order))[:, None], order] = np.arange(order.shape[1])[None, :]
    gt_rank = np.take_along_axis(rank, gt_units, axis=1).astype(np.float64)
    gt_rank[~np.isfinite(np.take_along_axis(scores, gt_units, axis=1))] = UNREACHABLE
    flat = np.sort(gt_rank, axis=None)
    need = flat[int(np.ceil(target * flat.size)) - 1]
    if not np.isfinite(need):
        return UNREACHABLE
    sorted_sizes = np.where(np.isfinite(np.take_along_axis(scores, order, axis=1)), unit_sizes[order], 0)
    return float(np.cumsum(sorted_sizes, axis=1)[:, int(need)].mean())


class Frontier:
    """Best (cost, label) per recall target; configs are picked on train, cost reported on test."""

    def __init__(self, n_rows: int):
        self.n = n_rows
        self.best: dict[str, dict[float, tuple[float, str]]] = {}

    def add(self, method: str, label: str, dots: float, scores, gt_units, unit_sizes) -> None:
        tr, te = slice(None, N_TRAIN), slice(N_TRAIN, None)
        slot = self.best.setdefault(method, {})
        for t in TARGETS:
            train_cost = dots + unit_cost(scores[tr], gt_units[tr], unit_sizes, t)
            if t in slot and slot[t][2] <= train_cost:
                continue
            test_cost = dots + unit_cost(scores[te], gt_units[te], unit_sizes, t)
            slot[t] = (test_cost, f"{label} dots={dots / self.n * 100:.1f}%", train_cost)

    def report(self) -> None:
        for method, slot in self.best.items():
            cells = "  ".join(
                f"R{int(t * 100)} {slot[t][0] / self.n * 100:5.1f}% [{slot[t][1]}]" for t in TARGETS if t in slot
            )
            print(f"  {method:<12} {cells}")


def top_t_mask(cd: np.ndarray, T: int) -> np.ndarray:
    mask = np.zeros(cd.shape, dtype=bool)
    mask[np.arange(len(cd))[:, None], np.argpartition(cd, min(T, cd.shape[1]) - 1, axis=1)[:, :T]] = True
    return mask


def flat_ivf(fr: Frontier, base, queries) -> None:
    for L in L_GRID:
        ivf = build_ivf(base, L)
        tr = truth(queries, ivf)
        cd = sq_dists(queries, ivf.centroids)
        cd[:, ivf.sizes == 0] = np.inf
        for b in GRID_B:
            fr.add("flat", f"L={L} β={b}", L, cd + b * ivf.rms2[None], tr.gt_cells, ivf.sizes)


def two_level(fr: Frontier, base, queries, kinds=("kmeans", "cone", "facet")) -> None:
    for L in TWO_LEVEL_L:
        ivf = build_ivf(base, L)
        tr = truth(queries, ivf)
        cd = sq_dists(queries, ivf.centroids)
        for m in TWO_LEVEL_M:
            for kind in kinds:
                owner, _, inv, cnt, means, rms2 = groups(ivf, partition(ivf, m, kind), m)
                dg = sq_dists(queries, means)
                gt_units = inv[tr.gt_rows]
                for T in (t for t in T_GRID if t <= L):
                    allowed = top_t_mask(cd, T)[:, owner]
                    dots = L + allowed.sum(1).mean()
                    for b in GRID_B:
                        sc = np.where(allowed, dg + b * rms2[None], np.inf)
                        fr.add(f"2lvl-{kind}", f"L={L} m={m} T={T} β={b}", dots, sc, gt_units, cnt)


def facet_rev(fr: Frontier, base, queries) -> None:
    for L in TWO_LEVEL_L:
        ivf = build_ivf(base, L)
        tr = truth(queries, ivf)
        cd = sq_dists(queries, ivf.centroids)
        owner, nbr, inv, cnt, means, rms2 = groups(ivf, ivf.second.astype(np.int64), L)
        dg = sq_dists(queries, means)
        gt_units = inv[tr.gt_rows]
        for T in (t for t in T_GRID if t <= L):
            mask = top_t_mask(cd, T)
            allowed = mask[:, owner] | mask[:, nbr]
            dots = L + allowed.sum(1).mean()
            for b in GRID_B:
                sc = np.where(allowed, dg + b * rms2[None], np.inf)
                fr.add("facet-rev", f"L={L} T={T} β={b} ({cnt.mean():.1f} rows/facet)", dots, sc, gt_units, cnt)


def run(name: str) -> None:
    base, queries = load(name)
    print(f"\n=== {name.upper()} N={len(base)} D={base.shape[1]}  cost = (routing dots + rows scanned) / N ===", flush=True)
    fr = Frontier(len(base))
    for step in (flat_ivf, two_level, facet_rev):
        t0 = time.time()
        step(fr, base, queries)
        print(f"  ({step.__name__} {time.time() - t0:.0f}s)", flush=True)
    fr.report()


if __name__ == "__main__":
    for ds in sys.argv[1:] or ("dbpedia", "sift", "glove"):
        run(ds)
