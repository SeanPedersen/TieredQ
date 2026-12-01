"""First-principles anatomy of IVF list pruning & the oracle gap on 10k datasets.

Measures:
1. Exact oracle ceiling (how many lists/vectors actually contain the top-10 neighbors).
2. Centroid vs mean-distance (d^2 + r^2) baselines (fixed nprobe, running-kth adaptive, oracle-kth).
3. Subspace oracle ceiling: how much of the oracle survives in global PCA-P (P=8..256).
4. Boundary-shell hypothesis: are missed GT vectors low-margin / high-radius boundary vectors?
5. Cross-boundary / 2nd-centroid adjacency check: does c_2(x*) sit near q?
"""

from __future__ import annotations

import time
from pathlib import Path

import faiss
import numpy as np

CACHE_DIR = Path("/home/sean/projects/TieredQ/ann-prototypes/hyperhull-ivf/.cache")
DATASETS = ("dbpedia", "sift", "glove")
LIST_COUNTS = (100, 256)
K = 10
TARGETS = (0.90, 0.95, 0.99)


def sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.einsum("ij,ij->i", a, a)[:, None]
    b2 = np.einsum("ij,ij->i", b, b)[None, :]
    return np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)


def build_ivf(base: np.ndarray, n_lists: int, seed: int = 42):
    d = base.shape[1]
    km = faiss.Kmeans(d, n_lists, niter=20, seed=seed, min_points_per_centroid=1, verbose=False)
    km.train(base)
    centroids = km.centroids.copy()
    d2_assign = sq_dists(base, centroids)
    part = np.argpartition(d2_assign, 1, axis=1)[:, :2]
    # Ensure part[:, 0] is strictly nearest and part[:, 1] is 2nd nearest
    d0 = d2_assign[np.arange(len(base)), part[:, 0]]
    d1 = d2_assign[np.arange(len(base)), part[:, 1]]
    swap = d1 < d0
    c1 = np.where(swap, part[:, 1], part[:, 0])
    c2 = np.where(swap, part[:, 0], part[:, 1])
    d1_min = np.minimum(d0, d1)
    d2_min = np.maximum(d0, d1)
    margin = d2_min - d1_min  # >= 0, small means right on Voronoi boundary

    order = np.argsort(c1, kind="stable")
    vectors = base[order]
    c1_ord = c1[order]
    c2_ord = c2[order]
    margin_ord = margin[order]
    counts = np.bincount(c1_ord, minlength=n_lists)
    offsets = np.concatenate([[0], np.cumsum(counts)])

    # Recompute exact member means (centroid = mean of assigned members)
    means = np.zeros_like(centroids)
    nonempty = counts > 0
    means[nonempty] = np.add.reduceat(vectors, offsets[:-1][nonempty], axis=0) / counts[nonempty, None]
    means[~nonempty] = centroids[~nonempty]

    # Per-member squared radius around exact mean
    cell_of_row = np.repeat(np.arange(n_lists), counts)
    diff = vectors - means[cell_of_row]
    rad2 = np.einsum("ij,ij->i", diff, diff)
    rms2 = np.zeros(n_lists, dtype=np.float32)
    rms2[nonempty] = np.add.reduceat(rad2, offsets[:-1][nonempty]) / counts[nonempty]
    max_r = np.zeros(n_lists, dtype=np.float32)
    max_r[nonempty] = np.sqrt(np.maximum.reduceat(rad2, offsets[:-1][nonempty]))

    return dict(
        vectors=vectors,
        centroids=means,
        km_centroids=centroids,
        offsets=offsets,
        sizes=counts,
        cell_of_row=cell_of_row,
        c2_of_row=c2_ord,
        margin_of_row=margin_ord,
        rad2_of_row=rad2,
        rms2=rms2,
        max_r=max_r,
    )


def eval_ranking(scores: np.ndarray, gt_cells: np.ndarray, sizes: np.ndarray) -> dict[float, tuple[int, float, float]]:
    """Return per target: (fixed_nprobe, mean_vecs_frac, lists_pruned_pct)."""
    Q, L = scores.shape
    order = np.argsort(scores, axis=1, kind="stable")
    rank = np.empty_like(order)
    rows = np.arange(Q)[:, None]
    rank[rows, order] = np.arange(L)[None, :]
    gt_rank = np.take_along_axis(rank, gt_cells, axis=1)
    gt_rank[~np.isfinite(np.take_along_axis(scores, gt_cells, axis=1))] = L + 1

    cum_vecs = np.cumsum(sizes[order], axis=1)
    N = sizes.sum()
    out = {}
    for t in TARGETS:
        need = np.sort(gt_rank, axis=None)
        nprobe = int(need[int(np.ceil(t * need.size)) - 1]) + 1
        nprobe_clamped = min(nprobe, L)
        vec_frac = float(cum_vecs[:, nprobe_clamped - 1].mean()) / N
        prune_pct = (1.0 - nprobe_clamped / L) * 100.0
        out[t] = (nprobe_clamped, vec_frac, prune_pct)
    return out


def eval_per_query_oracle_lists(gt_cells: np.ndarray, sizes: np.ndarray, L: int):
    """Per-query optimal: visit ONLY lists that contain >= 1 GT neighbor."""
    Q = len(gt_cells)
    distinct = np.array([len(set(r.tolist())) for r in gt_cells])
    vecs = np.array([sizes[list(set(r.tolist()))].sum() for r in gt_cells])
    N = sizes.sum()
    return dict(
        mean_lists=float(distinct.mean()),
        median_lists=float(np.median(distinct)),
        p95_lists=float(np.percentile(distinct, 95)),
        max_lists=int(distinct.max()),
        prune_pct=(1.0 - distinct.mean() / L) * 100.0,
        vec_frac=float(vecs.mean()) / N,
    )


def eval_adaptive_pruning(
    scores: np.ndarray,
    gt_cells: np.ndarray,
    sizes: np.ndarray,
    list_topk_d: np.ndarray,
    true_kth: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
):
    """Compare oracle-kth threshold pruning vs realistic running-kth adaptive stopping."""
    Q, L = scores.shape
    N = sizes.sum()
    taus = np.geomspace(0.4, 2.5, 80)

    # 1. Oracle-kth pruning: keep list l iff score(q, l) <= tau * true_kth(q)
    best_oracle_kth = {}
    for target in (0.95, 0.99):
        best_tau, best_frac = None, 1.0
        for tau in taus:
            keep = scores[train_idx] <= tau * true_kth[train_idx, None]
            rec = np.take_along_axis(keep, gt_cells[train_idx], axis=1).mean()
            frac = (keep * sizes[None, :]).sum(1).mean() / N
            if rec >= target and frac < best_frac:
                best_frac, best_tau = frac, tau
        if best_tau is not None:
            keep = scores[test_idx] <= best_tau * true_kth[test_idx, None]
            rec_te = float(np.take_along_axis(keep, gt_cells[test_idx], axis=1).mean())
            frac_te = float((keep * sizes[None, :]).sum(1).mean() / N)
            lists_te = float(keep.sum(1).mean())
            best_oracle_kth[target] = (lists_te, frac_te, rec_te, best_tau)
        else:
            best_oracle_kth[target] = None

    # 2. Realistic online running-kth stopping: visit lists in score order, stop when next score > tau * running_kth
    # Precompute running kth along score order for each query
    order = np.argsort(scores, axis=1, kind="stable")
    rows = np.arange(Q)[:, None]
    ord_scores = np.take_along_axis(scores, order, axis=1)  # (Q, L)
    # list_topk_d is (Q, L, K) sorted ascending; accumulate running kth
    ord_d = list_topk_d[rows, order]  # (Q, L, K)
    running_kth = np.empty((Q, L), dtype=np.float32)
    buf = np.full((Q, K), np.inf, dtype=np.float32)
    for step in range(L):
        buf = np.partition(np.concatenate([buf, ord_d[:, step]], axis=1), K - 1, axis=1)[:, :K]
        running_kth[:, step] = buf.max(axis=1)

    rank = np.empty_like(order)
    rank[rows, order] = np.arange(L)[None, :]
    gt_rank = np.take_along_axis(rank, gt_cells, axis=1)
    cum_vecs = np.cumsum(sizes[order], axis=1)

    best_online = {}
    for target in (0.95, 0.99):
        best_tau, best_frac = None, 1.0
        for tau in taus:
            # Stop after step s (1-indexed visits = s+1) at first s where ord_scores[:, s+1] > tau * running_kth[:, s]
            stop_cond = ord_scores[train_idx, 1:] > tau * running_kth[train_idx, :-1]
            any_stop = stop_cond.any(axis=1)
            n_visit = np.where(any_stop, stop_cond.argmax(axis=1) + 1, L)
            rec = (gt_rank[train_idx] < n_visit[:, None]).mean()
            frac = cum_vecs[train_idx, n_visit - 1].mean() / N
            if rec >= target and frac < best_frac:
                best_frac, best_tau = frac, tau
        if best_tau is not None:
            stop_cond = ord_scores[test_idx, 1:] > best_tau * running_kth[test_idx, :-1]
            any_stop = stop_cond.any(axis=1)
            n_visit = np.where(any_stop, stop_cond.argmax(axis=1) + 1, L)
            rec_te = float((gt_rank[test_idx] < n_visit[:, None]).mean())
            frac_te = float(cum_vecs[test_idx, n_visit - 1].mean() / N)
            best_online[target] = (float(n_visit.mean()), frac_te, rec_te, best_tau)
        else:
            best_online[target] = None

    return best_oracle_kth, best_online


def fmt_rank(res: dict[float, tuple[int, float, float]], L: int) -> str:
    parts = []
    for t in TARGETS:
        np_, vf, pp = res[t]
        parts.append(f"R{int(t*100)}: {np_:3d}/{L} ({vf*100:4.1f}%v)")
    return "  |  ".join(parts)


def run_dataset(name: str):
    d = np.load(CACHE_DIR / f"exp10k_{name}.npz")
    base = d["base"].astype(np.float32)
    queries = d["queries"].astype(np.float32)
    N, D = base.shape
    Q = len(queries)
    train_idx = np.arange(Q // 2)
    test_idx = np.arange(Q // 2, Q)

    print(f"\n{'='*96}")
    print(f"DATASET: {name.upper()}  N={N}  D={D}  Q={Q} (500 train / 500 test)")
    print(f"{'='*96}")

    # Global PCA once
    mu_g = base.mean(0)
    xc = base - mu_g
    cov = (xc.T @ xc) / N
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[::-1]
    basis = eigvecs[:, ::-1].T.astype(np.float32)  # (D, D)
    cum_var = np.cumsum(np.maximum(eigvals, 0)) / np.maximum(eigvals.sum(), 1e-12)
    var_str = "  ".join(f"P{p}={cum_var[min(p, D)-1]*100:.1f}%" for p in (8, 16, 32, 64, 128, 256) if p <= D)
    print(f"Global PCA variance captured: {var_str}")

    for L in LIST_COUNTS:
        t0 = time.perf_counter()
        ivf = build_ivf(base, L)
        vecs = ivf["vectors"]
        offsets = ivf["offsets"]
        sizes = ivf["sizes"]
        nonempty = sizes > 0
        cell_of_row = ivf["cell_of_row"]

        # Exact distances (Q, N)
        d_all = sq_dists(queries, vecs)
        gt_rows = np.argpartition(d_all, K - 1, axis=1)[:, :K]
        gt_d = np.take_along_axis(d_all, gt_rows, axis=1)
        true_kth = gt_d.max(axis=1)
        gt_cells = cell_of_row[gt_rows]

        # Exact min distance per list (oracle) & per-list top-K distances
        oracle_scores = np.full((Q, L), np.inf, dtype=np.float32)
        oracle_scores[:, nonempty] = np.minimum.reduceat(d_all, offsets[:-1][nonempty], axis=1)

        list_topk_d = np.full((Q, L, K), np.inf, dtype=np.float32)
        for l in range(L):
            a, b = offsets[l], offsets[l + 1]
            if b == a:
                continue
            dl = d_all[:, a:b]
            m = b - a
            if m <= K:
                list_topk_d[:, l, :m] = np.sort(dl, axis=1)
            else:
                list_topk_d[:, l, :] = np.sort(np.partition(dl, K - 1, axis=1)[:, :K], axis=1)

        print(f"\n--- {name.upper()}  L={L} (mean size={sizes[nonempty].mean():.1f}, min={sizes[nonempty].min()}, max={sizes.max()}, built {time.perf_counter()-t0:.1f}s) ---")

        # 1. Per-query oracle ceiling
        pq_orc = eval_per_query_oracle_lists(gt_cells[test_idx], sizes, L)
        print(
            f"  PER-QUERY EXACT ORACLE (perfect list set): "
            f"mean={pq_orc['mean_lists']:.2f}/{L} lists (med={pq_orc['median_lists']:.0f}, p95={pq_orc['p95_lists']:.0f}, max={pq_orc['max_lists']})  "
            f"PRUNED={pq_orc['prune_pct']:.1f}% lists  scanned={pq_orc['vec_frac']*100:.2f}% vecs"
        )

        # 2. Ranking baselines (fixed nprobe)
        c_scores = sq_dists(queries, ivf["centroids"])
        c_scores[:, ~nonempty] = np.inf
        mean_scores = c_scores + ivf["rms2"][None, :]
        mean_scores[:, ~nonempty] = np.inf

        # Tuned beta*r^2
        betas = np.linspace(-0.5, 2.0, 26)
        best_beta = min(betas, key=lambda b: eval_ranking(c_scores[train_idx] + b * ivf["rms2"][None, :], gt_cells[train_idx], sizes)[0.99][1])
        beta_scores = c_scores + best_beta * ivf["rms2"][None, :]

        print(f"  {'Method (fixed nprobe, test Q=500)':<36}  Ranking: nprobe/L (% vectors scanned)")
        print(f"  {'  oracle (true min per list)':<36}  {fmt_rank(eval_ranking(oracle_scores[test_idx], gt_cells[test_idx], sizes), L)}")
        print(f"  {'  centroid ||q-c||^2':<36}  {fmt_rank(eval_ranking(c_scores[test_idx], gt_cells[test_idx], sizes), L)}")
        print(f"  {'  mean dist ||q-c||^2 + rms^2':<36}  {fmt_rank(eval_ranking(mean_scores[test_idx], gt_cells[test_idx], sizes), L)}")
        print(f"  {f'  centroid + {best_beta:.2f}*rms^2':<36}  {fmt_rank(eval_ranking(beta_scores[test_idx], gt_cells[test_idx], sizes), L)}")

        # Adaptive stopping vs Oracle-kth pruning for oracle, centroid, mean_dist
        print("  Adaptive pruning (test Q=500): [lists visited, %vecs scanned, actual R@10]")
        for label, sc in [("oracle", oracle_scores), ("centroid", c_scores), ("mean(d2+r2)", mean_scores)]:
            ok, on = eval_adaptive_pruning(sc, gt_cells, sizes, list_topk_d, true_kth, train_idx, test_idx)
            s_ok = "  ".join(
                f"ok@{int(t*100)}:{ok[t][0]:5.1f}L/{ok[t][1]*100:4.1f}%v(R={ok[t][2]:.3f})" if ok[t] else f"ok@{int(t*100)}:N/A"
                for t in (0.95, 0.99)
            )
            s_on = "  ".join(
                f"run@{int(t*100)}:{on[t][0]:5.1f}L/{on[t][1]*100:4.1f}%v(R={on[t][2]:.3f})" if on[t] else f"run@{int(t*100)}:N/A"
                for t in (0.95, 0.99)
            )
            print(f"    {label:<12} | {s_ok} | {s_on}")

        # 3. Subspace oracle ceiling (global PCA-P)
        print("  Subspace oracle ceiling (true min over members using ONLY global PCA-P + resid norm, gamma=0):")
        z_all = (vecs - mu_g) @ basis.T
        zq_all = (queries - mu_g) @ basis.T
        v_n2 = np.einsum("ij,ij->i", vecs - mu_g, vecs - mu_g)
        q_n2 = np.einsum("ij,ij->i", queries - mu_g, queries - mu_g)
        for P in (8, 16, 32, 64, 128, 256):
            if P > D:
                continue
            zp = z_all[:, :P]
            zqp = zq_all[:, :P]
            ox2 = np.maximum(v_n2 - np.einsum("ij,ij->i", zp, zp), 0.0)
            oq2 = np.maximum(q_n2 - np.einsum("ij,ij->i", zqp, zqp), 0.0)
            dp = sq_dists(zqp[test_idx], zp) + oq2[test_idx, None] + ox2[None, :]
            sc_p = np.full((len(test_idx), L), np.inf, dtype=np.float32)
            sc_p[:, nonempty] = np.minimum.reduceat(dp, offsets[:-1][nonempty], axis=1)
            print(f"    PCA-{P:<3d} member oracle              {fmt_rank(eval_ranking(sc_p, gt_cells[test_idx], sizes), L)}")

        # 4. Boundary-shell hypothesis: what if each list ONLY keeps p% of its members as hull?
        print("  Boundary-shell oracle (ranking lists using ONLY p% of members + centroid):")
        rng_sh = np.random.default_rng(0)
        for frac in (0.10, 0.25):
            for mode in ("low-margin", "high-radius", "random"):
                sc_sh = mean_scores[test_idx].copy()
                d_te = d_all[test_idx]
                for l in range(L):
                    a, b = offsets[l], offsets[l + 1]
                    m = b - a
                    if m == 0:
                        continue
                    take = max(1, int(np.ceil(frac * m)))
                    if mode == "low-margin":
                        idx_l = a + np.argsort(ivf["margin_of_row"][a:b])[:take]
                    elif mode == "high-radius":
                        idx_l = a + np.argsort(-ivf["rad2_of_row"][a:b])[:take]
                    else:
                        idx_l = a + rng_sh.choice(m, size=take, replace=False)
                    sc_sh[:, l] = d_te[:, idx_l].min(axis=1)
                print(f"    {int(frac*100):2d}% {mode:<12} shell           {fmt_rank(eval_ranking(sc_sh, gt_cells[test_idx], sizes), L)}")

        # 5. Anatomy of HARD GT neighbors (those in lists ranked > 10 by mean_scores)
        order_m = np.argsort(mean_scores[test_idx], axis=1)
        rank_m = np.empty_like(order_m)
        rank_m[np.arange(len(test_idx))[:, None], order_m] = np.arange(L)[None, :]
        gt_r = gt_rows[test_idx]  # (Q_te, K)
        gt_c = gt_cells[test_idx]
        gt_c_rank = np.take_along_axis(rank_m, gt_c, axis=1)  # rank of GT's own list
        gt_c2 = ivf["c2_of_row"][gt_r]  # 2nd nearest centroid of the GT vector!
        gt_c2_rank = np.take_along_axis(rank_m, gt_c2, axis=1)  # rank of GT's 2nd centroid!

        hard = gt_c_rank >= 10
        if hard.any():
            hard_rows = gt_r[hard]
            hard_cells = gt_c[hard]
            all_rad = np.sqrt(ivf["rad2_of_row"])
            # Percentile of GT vector's radius and margin within its own cell
            rad_pcts, margin_pcts = [], []
            for r_id, c_id in zip(hard_rows, hard_cells):
                a, b = offsets[c_id], offsets[c_id + 1]
                rad_pcts.append((ivf["rad2_of_row"][a:b] <= ivf["rad2_of_row"][r_id]).mean())
                margin_pcts.append((ivf["margin_of_row"][a:b] <= ivf["margin_of_row"][r_id]).mean())
            # Also check cosine alignment of (q - c) with (x* - c)
            q_hard_idx = np.where(hard)[0]
            qv = queries[test_idx][q_hard_idx]
            xv = vecs[hard_rows]
            cv = ivf["centroids"][hard_cells]
            u = qv - cv
            v = xv - cv
            cos_align = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
            print(
                f"  ANATOMY of hard GT neighbors (list centroid rank >= 10, n={hard.sum()}/{hard.size} = {hard.mean()*100:.1f}%):\n"
                f"    radius percentile within own list: med={np.median(rad_pcts)*100:.1f}%, mean={np.mean(rad_pcts)*100:.1f}% (50%=random, 100%=outermost)\n"
                f"    margin percentile within own list: med={np.median(margin_pcts)*100:.1f}%, mean={np.mean(margin_pcts)*100:.1f}% (0%=tightest boundary)\n"
                f"    c2(x*) rank for q: med={np.median(gt_c2_rank[hard]):.1f}, <=5: {(gt_c2_rank[hard] < 5).mean()*100:.1f}%, <=10: {(gt_c2_rank[hard] < 10).mean()*100:.1f}%, <own_rank: {(gt_c2_rank[hard] < gt_c_rank[hard]).mean()*100:.1f}%\n"
                f"    cos(q-c, x*-c): med={np.median(cos_align):.3f}, p25={np.percentile(cos_align, 25):.3f}, p75={np.percentile(cos_align, 75):.3f}"
            )


if __name__ == "__main__":
    for ds in DATASETS:
        run_dataset(ds)
