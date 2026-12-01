"""Exp 2: which LIST-level summary approaches the oracle? (exact distances: ceilings, not encodings)

Exp 1 showed: hard GT members are NOT boundary/outer members (low-margin and high-radius shells
rank worse than random subsets), but they lean toward the query (cos(q-c, x*-c) ≈ 0.3 in 1536-d).
So the hull must answer "which members face this query direction" — a support-function question.
Queries live near the data, so only directions toward other data matter. Candidates:

  centroid(+β r²)    baseline
  spill (SOAR-like)  every member also stored in its 2nd-nearest list (index change, cost counts copies)
  facets             members grouped by 2nd-nearest centroid j; min over facet means (+β r_f²)
  sub-balls m        k-means inside the list; min over sub-centroids (+β r²)
  witnesses H        H members per list that are most often the list's nearest member for
                     pseudo-queries (= the base vectors themselves, leave-one-out k-NN); random H control
  gain table         G[a, l] = mean over pseudo-queries y in list a of (min_x∈l |y-x|² - |y-c_l|²);
                     score_l(q) = |q-c_l|² + G[a(q), l]       (a(q) = q's nearest list)
  vote table         P[a, l] = share of pseudo-queries in a whose 10-NN touch l; score = d² - λ·P

Usage: exp2_list_summaries.py [dataset ...] [--lists L]
"""
from __future__ import annotations

import sys
import time

import numpy as np
from common import K, N_TRAIN, Ivf, Truth, build_ivf, fmt, list_min, load, needed, sq_dists, truth, tune

BETAS = np.round(np.linspace(-0.5, 2.0, 11), 2)


def report(label: str, scores: np.ndarray, tr: Truth, sizes, extra: str = "") -> None:
    res = needed(scores[N_TRAIN:], tr.gt_cells[N_TRAIN:], sizes)
    print(f"  {label:<34} {fmt(res)}  {extra}", flush=True)


def spill_reference(ivf: Ivf, centroid_scores: np.ndarray, tr: Truth) -> None:
    """Members duplicated into their 2nd list: GT found if either list is probed; cost counts copies."""
    L = ivf.n_lists
    spill_sizes = ivf.sizes + np.bincount(ivf.second, minlength=L)
    sc = centroid_scores[N_TRAIN:]
    order = np.argsort(sc, axis=1)
    rank = np.empty_like(order)
    rank[np.arange(len(order))[:, None], order] = np.arange(L)[None, :]
    rows = tr.gt_rows[N_TRAIN:]
    r1 = np.take_along_axis(rank, ivf.cell[rows], axis=1)
    r2 = np.take_along_axis(rank, ivf.second[rows], axis=1)
    flat = np.sort(np.minimum(r1, r2), axis=None)
    cum = np.cumsum(spill_sizes[order], axis=1)
    parts = []
    for t in (0.90, 0.95, 0.99):
        n = int(flat[int(np.ceil(t * flat.size)) - 1]) + 1
        parts.append(f"R{int(t * 100)} {n:4d}L {cum[:, n - 1].mean() / ivf.sizes.sum() * 100:5.1f}%v")
    print(f"  {'spill to 2nd list (2x storage)':<34} {'  '.join(parts)}", flush=True)


def group_means(ivf: Ivf, labels: np.ndarray):
    """Means and rms² of member groups (list, label); returns (means, rms2, owner list)."""
    key = ivf.cell.astype(np.int64) * (labels.max() + 1) + labels
    uniq, inv = np.unique(key, return_inverse=True)
    counts = np.bincount(inv)
    means = np.zeros((len(uniq), ivf.vectors.shape[1]), dtype=np.float32)
    np.add.at(means, inv, ivf.vectors)
    means /= counts[:, None]
    rad2 = ((ivf.vectors - means[inv]) ** 2).sum(1)
    rms2 = np.bincount(inv, rad2) / counts
    owner = (uniq // (labels.max() + 1)).astype(np.int64)
    return means, rms2.astype(np.float32), owner, counts


def min_over_groups(d: np.ndarray, owner: np.ndarray, L: int) -> np.ndarray:
    out = np.full((len(d), L), np.inf, dtype=np.float32)
    for g_start in range(0, d.shape[1], 4096):
        sl = slice(g_start, g_start + 4096)
        np.minimum.at(out.T, owner[sl], d[:, sl].T)
    return out


def sub_ball_labels(ivf: Ivf, m: int, seed: int = 0) -> np.ndarray:
    import faiss

    labels = np.zeros(len(ivf.vectors), dtype=np.int64)
    for l in range(ivf.n_lists):
        a, b = ivf.offsets[l], ivf.offsets[l + 1]
        k = min(m, b - a)
        if k <= 1:
            continue
        km = faiss.Kmeans(ivf.vectors.shape[1], k, niter=15, seed=seed, min_points_per_centroid=1, verbose=False)
        km.train(ivf.vectors[a:b])
        labels[a:b] = sq_dists(ivf.vectors[a:b], km.centroids).argmin(1)
    return labels


def pseudo_query_stats(ivf: Ivf):
    """Leave-one-out k-NN of every base row: per-list nearest member (witness) and the min distances."""
    d = sq_dists(ivf.vectors, ivf.vectors)
    np.fill_diagonal(d, np.inf)
    mins = list_min(d, ivf)  # (N, L)
    knn = np.argpartition(d, K - 1, axis=1)[:, :K]
    knn_cells = ivf.cell[knn]
    # witness of list l for pseudo-query y = argmin member, only where l is relevant (holds one of y's 10-NN)
    witness_count = np.zeros(len(ivf.vectors), dtype=np.int64)
    for y in range(len(ivf.vectors)):
        for l in np.unique(knn_cells[y]):
            a, b = ivf.offsets[l], ivf.offsets[l + 1]
            witness_count[a + np.argmin(d[y, a:b])] += 1
    return mins, knn_cells, witness_count


def run(name: str, L: int) -> None:
    base, queries = load(name)
    t0 = time.perf_counter()
    ivf = build_ivf(base, L)
    tr = truth(queries, ivf)
    sizes = ivf.sizes
    print(f"\n=== {name.upper()} N={len(base)} D={base.shape[1]} L={L} (test Q={len(queries) - N_TRAIN}) ===", flush=True)
    report("oracle", tr.oracle, tr, sizes)
    cd = sq_dists(queries, ivf.centroids)
    cd[:, sizes == 0] = np.inf
    report("centroid", cd, tr, sizes)
    b = tune(lambda b: cd + b * ivf.rms2[None], BETAS, tr, sizes)
    report(f"centroid + {b}·r²", cd + b * ivf.rms2[None], tr, sizes)
    spill_reference(ivf, cd, tr)

    # --- facets (2nd-nearest centroid groups) and k-means sub-balls, exact full-dim means
    for label, labels in [("facets(2nd centroid)", ivf.second.astype(np.int64))] + [
        (f"sub-balls m={m}", sub_ball_labels(ivf, m)) for m in (4, 8)
    ]:
        means, rms2, owner, counts = group_means(ivf, labels)
        dg = sq_dists(queries, means)
        bb = tune(lambda b: min_over_groups(dg + b * rms2[None], owner, L), BETAS, tr, sizes)
        report(f"{label} +{bb}·r²", min_over_groups(dg + bb * rms2[None], owner, L), tr, sizes,
               f"[{len(means) / L:.1f} groups/list]")

    # --- pseudo-query (data-as-queries) derived summaries
    t1 = time.perf_counter()
    mins, knn_cells, witness_count = pseudo_query_stats(ivf)
    print(f"  (pseudo-query stats {time.perf_counter() - t1:.1f}s)", flush=True)
    d_rows = sq_dists(queries, ivf.vectors)
    rng = np.random.default_rng(0)
    for H in (1, 2, 4, 8):
        for kind in ("witness", "random"):
            keep = np.zeros(len(ivf.vectors), dtype=bool)
            for l in range(L):
                a, b_ = ivf.offsets[l], ivf.offsets[l + 1]
                m = b_ - a
                if m == 0:
                    continue
                take = min(H, m)
                pick = np.argsort(-witness_count[a:b_], kind="stable")[:take] if kind == "witness" else rng.choice(m, take, replace=False)
                keep[a + pick] = True
            dw = np.where(keep[None], d_rows, np.inf)
            wmin = list_min(dw, ivf)
            g = tune(lambda g: np.minimum(wmin, cd + g * ivf.rms2[None]), (0.5, 1.0, 1.5, 2.0, 1e9), tr, sizes)
            report(f"{kind} H={H} ∪ centroid(+{g:g}r²)", np.minimum(wmin, cd + g * ivf.rms2[None]), tr, sizes)

    # gain table G[a, l]
    pc = sq_dists(ivf.vectors, ivf.centroids)
    gain = mins - pc  # (N, L) <= 0 roughly
    a_of = ivf.cell
    G = np.zeros((L, L), dtype=np.float32)
    np.add.at(G, a_of, np.where(np.isfinite(gain), gain, 0))
    G /= np.maximum(sizes, 1)[:, None]
    nearest = np.argmin(cd, axis=1)
    report("gain table G[a(q), l] (L² floats)", cd + G[nearest], tr, sizes)
    # soft: best over q's T nearest lists, penalized by how much farther that list is
    top = np.argsort(cd, axis=1)[:, :3]
    for T in (2, 3):
        def soft(mu, T=T):
            best = np.full_like(cd, np.inf)
            for t in range(T):
                a = top[:, t]
                pen = mu * (cd[np.arange(len(cd)), a] - cd[np.arange(len(cd)), top[:, 0]])
                best = np.minimum(best, cd + G[a] + pen[:, None])
            return best
        mu = tune(soft, (0.0, 0.5, 1.0, 2.0), tr, sizes)
        report(f"gain table soft T={T} μ={mu}", soft(mu), tr, sizes)

    # vote table P[a, l]
    P = np.zeros((L, L), dtype=np.float32)
    for y in range(len(ivf.vectors)):
        P[a_of[y], np.unique(knn_cells[y])] += 1
    P /= np.maximum(sizes, 1)[:, None]
    scale = np.median(cd, axis=1, keepdims=True)
    lam = tune(lambda lm: cd - lm * scale * P[nearest], (0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0), tr, sizes)
    report(f"vote table d²-{lam}·med·P[a(q),l]", cd - lam * scale * P[nearest], tr, sizes,
           f"[nnz/row {np.count_nonzero(P) / L:.1f}]")
    print(f"  ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    L = 256
    if "--lists" in args:
        i = args.index("--lists")
        L = int(args[i + 1])
        args = args[:i] + args[i + 2 :]
    for ds in args or ("dbpedia", "sift", "glove"):
        run(ds, L)
