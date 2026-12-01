"""Exp 7: kernel mean embeddings as list summaries (Gaussian / Laplacian soft-min).

A centroid is the linear-kernel mean embedding of a list. With a shift-invariant kernel k_σ,
  s_l(q) = -log Σ_{x∈l} k_σ(q, x)
is a soft-min over members: σ→0 gives the oracle (true list min), σ→∞ centroid + r²-like ranking.
Random features make it one m-vector per list (S_l = Σ φ(x), score = -log φ(q)·S_l), so the
per-list cost is m flops versus D for a centroid (plus m·D once per query for φ(q)).

  exact      the soft-min itself (scans members): ceiling of the summary as a function of σ
  gauss-prf  positive random features (FAVOR+) for exp(-|q-x|²/2σ²); centred data, log-safe float64
  lapl-rff   random Fourier features for exp(-|q-x|/σ): w ~ multivariate Cauchy (N(0,I)/|N(0,1)|)
σ is set relative to s0 = sqrt(median kth NN distance²); tuned on train queries at R99.
Usage: exp7_kernel_embeddings.py [dataset ...] [--lists L]
"""
from __future__ import annotations

import sys

import numpy as np
from common import N_TRAIN, build_ivf, fmt, load, needed, sq_dists, truth, tune

SIGMA_GRID = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
FEATURES = (64, 256, 1024)
GRID_B = (-0.25, 0.0, 0.25, 0.5, 1.0)
SIZE_GRID = (0.0, 0.5, 1.0)  # score += α·log n_l: 0 = soft-min over the sum, 1 = mean embedding


def list_logsumexp(neg: np.ndarray, ivf) -> np.ndarray:
    """(Q, N) log-kernel values -> (Q, L) log Σ over each list's members."""
    starts = ivf.offsets[:-1]
    out = np.full((len(neg), ivf.n_lists), -np.inf)
    ne = ivf.sizes > 0
    top = np.maximum.reduceat(neg, starts[ne], axis=1)
    full_top = np.repeat(top, ivf.sizes[ne], axis=1)
    out[:, ne] = top + np.log(np.add.reduceat(np.exp(neg - full_top), starts[ne], axis=1))
    return out


def exact_scores(d2: np.ndarray, ivf, sigma: float, kind: str) -> np.ndarray:
    neg = -d2 / (2 * sigma**2) if kind == "gauss" else -np.sqrt(d2) / sigma
    return -list_logsumexp(neg.astype(np.float64), ivf)


def gauss_prf(xc: np.ndarray, qc: np.ndarray, ivf, sigma: float, m: int, rng) -> np.ndarray:
    w = rng.standard_normal((m, xc.shape[1]))
    def logphi(z):
        v = z.astype(np.float64) / sigma
        return v @ w.T - (v * v).sum(1, keepdims=True)
    lx = logphi(xc)
    starts, ne = ivf.offsets[:-1], ivf.sizes > 0
    top = np.maximum.reduceat(lx, starts[ne], axis=0)
    log_s = np.full((ivf.n_lists, m), -np.inf)
    log_s[ne] = top + np.log(np.add.reduceat(np.exp(lx - np.repeat(top, ivf.sizes[ne], axis=0)), starts[ne], axis=0))
    lq = logphi(qc)
    ms, mq = log_s.max(1, keepdims=True), lq.max(1, keepdims=True)
    dot = np.exp(lq - mq) @ np.exp(log_s - ms).T
    return -(np.log(np.maximum(dot, 1e-300)) + mq + ms.T)


def lapl_rff(xc: np.ndarray, qc: np.ndarray, ivf, sigma: float, m: int, rng) -> np.ndarray:
    D = xc.shape[1]
    w = rng.standard_normal((m, D)) / np.abs(rng.standard_normal((m, 1))) / sigma
    b = rng.uniform(0, 2 * np.pi, m)
    phi = lambda z: np.cos(z.astype(np.float64) @ w.T + b)
    starts, ne = ivf.offsets[:-1], ivf.sizes > 0
    s = np.zeros((ivf.n_lists, m))
    s[ne] = np.add.reduceat(phi(xc), starts[ne], axis=0)
    est = phi(qc) @ s.T * (2.0 / m)
    return -np.log(np.maximum(est, 1e-12))


def run(name: str, L: int) -> None:
    base, queries = load(name)
    ivf = build_ivf(base, L)
    tr = truth(queries, ivf)
    sizes, test = ivf.sizes, slice(N_TRAIN, None)
    cd = sq_dists(queries, ivf.centroids)
    cd[:, sizes == 0] = np.inf
    b0 = tune(lambda b: cd + b * ivf.rms2[None], GRID_B, tr, sizes)
    s0 = float(np.sqrt(np.median(tr.kth)))
    D = base.shape[1]
    print(f"\n=== {name.upper()} D={D} L={L} ({sizes.mean():.0f} rows/list)  s0={s0:.3g} ===")
    print(f"  {'oracle':<34} {fmt(needed(tr.oracle[test], tr.gt_cells[test], sizes))}")
    print(f"  {f'centroid +{b0}r² (cost D={D}/list)':<34} {fmt(needed((cd + b0 * ivf.rms2[None])[test], tr.gt_cells[test], sizes))}", flush=True)

    d2 = sq_dists(queries, ivf.vectors)
    log_n = np.log(np.maximum(sizes, 1))[None]
    for kind in ("gauss", "lapl"):
        for a in SIZE_GRID:
            row = []
            for s in SIGMA_GRID:
                sc = exact_scores(d2, ivf, s * s0, kind) + a * log_n
                row.append(f"σ={s:g}: {needed(sc[test], tr.gt_cells[test], sizes)[0.99][1] * 100:.1f}")
            print(f"  exact {kind} α={a:<3} R99 %v by σ/s0  " + "  ".join(row), flush=True)

    mean = ivf.vectors.mean(0)
    xc, qc = ivf.vectors - mean, queries - mean
    for label, fn in (("gauss-prf", gauss_prf), ("lapl-rff", lapl_rff)):
        for m in FEATURES:
            raw = {s: fn(xc, qc, ivf, s * s0, m, np.random.default_rng(0)) for s in SIGMA_GRID}
            s, a = tune(lambda p: raw[p[0]] + p[1] * log_n, [(s, a) for s in SIGMA_GRID for a in SIZE_GRID], tr, sizes)
            sc = raw[s] + a * log_n
            print(f"  {f'{label} m={m} σ={s:g}s0 α={a} (m/D={m / D:.2f})':<40} {fmt(needed(sc[test], tr.gt_cells[test], sizes))}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    lists = (64, 256)
    if "--lists" in args:
        i = args.index("--lists")
        lists, args = (int(args[i + 1]),), args[:i] + args[i + 2 :]
    for ds in args or ("dbpedia", "sift", "glove"):
        for L in lists:
            run(ds, L)
