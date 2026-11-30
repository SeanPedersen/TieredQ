"""Export a two-level index to the arrays of the C++ HullRouter (hyperhull_native).

Global PCA (pca_dims, fit on a data sample); coarse centroids kept as float in the first coarse_dims;
fine centroids (first fine_dims) and per-vector sketches (all pca_dims) stored as 4-bit per-dim scalar
codes (each with its own lo/step), packed for the AVX2 kernel: within each 64-dim block, byte j = code[j] | code[32+j] << 4.
Per-vector terms: sketch_bias = ||ẑ_x||² + o_x², sketch_resid = o_x (exact residual norm outside the PCA).
"""

import time
from dataclasses import dataclass

import numpy as np

from .two_stage import TwoLevel

CODE_LEVELS = 15
BLOCK_DIMS = 64
PCA_SAMPLE = 50_000
CHUNK = 65_536


@dataclass(frozen=True)
class SQ4:
    codes: np.ndarray  # (n, dims/2) packed uint8
    lo: np.ndarray
    step: np.ndarray
    norm2: np.ndarray  # ||dequantized||²


def pack4(codes: np.ndarray) -> np.ndarray:
    n, dims = codes.shape
    blocks = codes.reshape(n, dims // BLOCK_DIMS, 2, BLOCK_DIMS // 2)
    return (blocks[:, :, 0] | (blocks[:, :, 1] << 4)).reshape(n, dims // 2).astype(np.uint8)


def pack2(codes: np.ndarray) -> np.ndarray:
    """byte j = c[j] | c[Q+j] << 2 | c[2Q+j] << 4 | c[3Q+j] << 6, Q = dims/4."""
    n, dims = codes.shape
    q = codes.reshape(n, 4, dims // 4)
    return (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).astype(np.uint8)


TWO_BIT_SPAN = 1.494  # Gaussian-optimal 4-level uniform quantizer: levels at mean ± 0.498σ, ± 1.494σ
TIERED_SPAN = {1: 0.797885, 2: 1.494, 4: 2.55}  # Gaussian-optimal clipped uniform spans
TIERED_DIST = {0: 1.0, 1: 0.36338, 2: 0.1188, 4: 0.0115}  # Gaussian MSE per bit width


def allocate_tiered(variances: np.ndarray, budget_bytes: int, block: int = 32) -> tuple[int, int, int]:
    """TieredQ greedy variance-aware monotone bit allocation in {0, 1, 2, 4} bits per 32-dim block."""
    n_blocks = len(variances) // block
    block_var = variances[: n_blocks * block].reshape(n_blocks, block).sum(1)
    bits = [0] * n_blocks
    used_bits = 0
    budget_bits = budget_bytes * 8
    while True:
        best_gain, best_b, best_nxt = 0.0, -1, 0
        for b in range(n_blocks):
            cur = bits[b]
            if cur >= 4:
                continue
            nxt = 1 if cur == 0 else (2 if cur == 1 else 4)
            if b > 0 and bits[b - 1] < nxt:
                continue
            cost = (nxt - cur) * block
            if used_bits + cost > budget_bits:
                continue
            gain = float(block_var[b]) * (TIERED_DIST[cur] - TIERED_DIST[nxt]) / (nxt - cur)
            if gain > best_gain:
                best_gain, best_b, best_nxt = gain, b, nxt
        if best_b < 0:
            break
        used_bits += (best_nxt - bits[best_b]) * block
        bits[best_b] = best_nxt
    n4 = sum(1 for b in bits if b == 4) * block
    n2 = sum(1 for b in bits if b == 2) * block
    n1 = sum(1 for b in bits if b == 1) * block
    return (n4, n2, n1)


def pack_tiered(codes: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Pack uint8 codes (n, n4+n2+n1) into the AVX2 TieredQ layout (kernels.hpp)."""
    n = len(codes)
    n4, n2, n1 = shape
    parts = []
    off = 0
    if n4 > 0:
        c4 = codes[:, off : off + n4].reshape(n, n4 // 32, 2, 16)
        parts.append((c4[:, :, 0] | (c4[:, :, 1] << 4)).reshape(n, n4 // 2).astype(np.uint8))
        off += n4
    rem2 = n2
    while rem2 > 0:
        chunk = 128 if rem2 >= 128 else (64 if rem2 >= 64 else 32)
        q = chunk // 4
        c2 = codes[:, off : off + chunk].reshape(n, 4, q)
        parts.append((c2[:, 0] | (c2[:, 1] << 2) | (c2[:, 2] << 4) | (c2[:, 3] << 6)).astype(np.uint8))
        off += chunk
        rem2 -= chunk
    if n1 > 0:
        parts.append(np.packbits(codes[:, off : off + n1], axis=1, bitorder="little"))
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.uint8)


def sq_tiered(z: np.ndarray, shape: tuple[int, int, int], fit_mask: np.ndarray | None = None) -> tuple[SQ4, np.ndarray]:
    """Gaussian-optimal clipped uniform TieredQ quantization per dim according to (n4, n2, n1)."""
    n4, n2, n1 = shape
    dims = n4 + n2 + n1
    z_use = z[:, :dims]
    fit = z_use[fit_mask] if fit_mask is not None else z_use
    mu = fit.mean(0)
    sd = fit.std(0) + 1e-12
    lo = np.empty(dims, dtype=np.float32)
    step = np.empty(dims, dtype=np.float32)
    codes = np.empty((len(z_use), dims), dtype=np.uint8)
    deq = np.empty((len(z_use), dims), dtype=np.float32)
    off = 0
    for b, cnt in ((4, n4), (2, n2), (1, n1)):
        if cnt == 0:
            continue
        sl = slice(off, off + cnt)
        levels = (1 << b) - 1
        span = TIERED_SPAN[b]
        lo_s = (mu[sl] - span * sd[sl]).astype(np.float32)
        step_s = (2.0 * span * sd[sl] / levels).astype(np.float32)
        lo[sl], step[sl] = lo_s, step_s
        c = np.clip(np.rint((z_use[:, sl] - lo_s) / step_s), 0, levels).astype(np.uint8)
        codes[:, sl] = c
        deq[:, sl] = lo_s + c * step_s
        off += cnt
    return SQ4(pack_tiered(codes, shape), lo, step, (deq * deq).sum(1).astype(np.float32)), deq


def sq2(z: np.ndarray) -> SQ4:
    """Per-dim 2-bit uniform quantizer over mean ± TWO_BIT_SPAN·σ (clips the tails)."""
    mu, sigma = z.mean(0), z.std(0) + 1e-12
    lo = mu - TWO_BIT_SPAN * sigma
    step = 2 * TWO_BIT_SPAN * sigma / 3
    codes = np.clip(np.rint((z - lo) / step), 0, 3).astype(np.uint8)
    deq = lo + codes * step
    return SQ4(pack2(codes), lo.astype(np.float32), step.astype(np.float32), (deq * deq).sum(1).astype(np.float32))


def sq4(z: np.ndarray) -> SQ4:
    lo = z.min(0)
    step = np.maximum(z.max(0) - lo, 1e-12) / CODE_LEVELS
    codes = np.clip(np.rint((z - lo) / step), 0, CODE_LEVELS).astype(np.uint8)
    deq = lo + codes * step
    return SQ4(pack4(codes), lo.astype(np.float32), step.astype(np.float32), (deq * deq).sum(1).astype(np.float32))


def pca_basis(centered: np.ndarray, dims: int) -> np.ndarray:
    """Top `dims` principal directions (dims × D, by decreasing variance) of centered rows.

    Eigenvectors of the D × D scatter matrix: one GEMM + eigh instead of an SVD of the full sample
    (50k × 1536: SVD ~57 s wall on hartmut, dominating the whole build). Same subspace; signs may differ.
    """
    scatter = centered.T @ centered
    _, vectors = np.linalg.eigh(scatter.astype(np.float64))
    return np.ascontiguousarray(vectors[:, ::-1][:, :dims].T, dtype=np.float32)


def sq4_clipped(z: np.ndarray, span: float = 2.40, fit_mask: np.ndarray | None = None) -> tuple[SQ4, np.ndarray]:
    """Gaussian-clipped 4-bit uniform quantizer (mean ± span·σ): 3-4x lower MSE than unclipped min/max."""
    fit = z[fit_mask] if fit_mask is not None else z
    mu = fit.mean(0)
    sd = fit.std(0) + 1e-12
    lo = (mu - span * sd).astype(np.float32)
    step = (2.0 * span * sd / CODE_LEVELS).astype(np.float32)
    codes = np.clip(np.rint((z - lo) / step), 0, CODE_LEVELS).astype(np.uint8)
    deq = lo + codes * step
    return SQ4(pack4(codes), lo, step, (deq * deq).sum(1).astype(np.float32)), deq


def native_arrays(index: TwoLevel, pca_dims: int = 128, coarse_dims: int = 64, fine_dims: int = 128,
                  sketch_bits: int = 4, gamma: float = 0.5, seed: int = 0, timings: dict | None = None,
                  rerank_f16: bool = False, tiered: bool = False, bitplane: bool = False,
                  residual: bool = True, beta: float = 0.0,
                  fine_budget_bytes: int = 64, sketch_budget_bytes: int = 56) -> dict:
    """timings (optional) receives wall seconds of the stages: pca_s, project_s, quantize_s.

    bitplane=True enables bit-plane nested TieredQ (32 B 2-bit MSB pass-1 -> exact 4-bit clipped PCA-256
    pass-2 for both fine centroids and residual/absolute member sketches + optional beta * r^2).
    """
    clock = time.perf_counter()
    vectors = index.vectors
    rng = np.random.default_rng(seed)
    sample = np.asarray(vectors[rng.choice(len(vectors), size=min(PCA_SAMPLE, len(vectors)), replace=False)], dtype=np.float32)
    mean = sample.mean(0).astype(np.float32)
    proj = pca_basis(sample - mean, pca_dims)
    pca_s = time.perf_counter() - clock

    clock = time.perf_counter()
    z = np.empty((len(vectors), pca_dims), dtype=np.float32)
    norm2 = np.empty(len(vectors), dtype=np.float32)
    resid2 = np.empty(len(vectors), dtype=np.float32)
    for s in range(0, len(vectors), CHUNK):
        centered = np.asarray(vectors[s : s + CHUNK], dtype=np.float32) - mean
        z_chunk = centered @ proj.T
        z[s : s + CHUNK] = z_chunk
        n2 = (centered * centered).sum(1)
        norm2[s : s + CHUNK] = n2
        resid2[s : s + CHUNK] = np.maximum(n2 - (z_chunk ** 2).sum(1), 0)
    project_s = time.perf_counter() - clock

    clock = time.perf_counter()
    stored_dtype = np.float16 if (rerank_f16 or vectors.dtype == np.float16) else np.float32
    if bitplane:
        sizes = np.diff(index.fine_offsets)
        nonempty = sizes > 0
        cell_of_row = np.repeat(np.arange(len(sizes)), sizes)
        cent_z = ((index.fine_centroids - mean) @ proj.T).astype(np.float32)
        fine, cent_hat = sq4_clipped(cent_z, span=2.55, fit_mask=nonempty)
        if residual:
            e = z - cent_hat[cell_of_row]
            sketch, e_hat = sq4_clipped(e, span=2.40)
            cross = 2.0 * (cent_hat[cell_of_row] * e_hat).sum(1)
            sketch_bias = (sketch.norm2 + cross + resid2).astype(np.float32)
        else:
            sketch, _ = sq4_clipped(z, span=2.40)
            sketch_bias = (sketch.norm2 + resid2).astype(np.float32)
        fine_rank_bias = fine.norm2
        if beta != 0.0:
            cent_full_n2 = ((index.fine_centroids - mean) ** 2).sum(1)
            mean_x_n2 = np.zeros(len(sizes), dtype=np.float32)
            mean_x_n2[nonempty] = np.add.reduceat(norm2, index.fine_offsets[:-1][nonempty]) / sizes[nonempty]
            r2 = np.maximum(mean_x_n2 - cent_full_n2, 0.0)
            fine_rank_bias = (fine.norm2 + beta * r2).astype(np.float32)
        if timings is not None:
            timings.update(pca_s=pca_s, project_s=project_s, quantize_s=time.perf_counter() - clock)
        return dict(
            mean=mean,
            proj=proj,
            proj_offset=(proj @ mean).astype(np.float32),
            coarse_z=np.ascontiguousarray(((index.coarse_centroids - mean) @ proj.T)[:, :coarse_dims], dtype=np.float32),
            fine_codes=fine.codes, fine_lo=fine.lo, fine_step=fine.step, fine_bias=fine.norm2,
            fine_rank_bias=fine_rank_bias,
            sketch_codes=sketch.codes, sketch_lo=sketch.lo, sketch_step=sketch.step,
            sketch_bias=sketch_bias,
            sketch_resid=np.sqrt(resid2).astype(np.float32),
            vectors=np.ascontiguousarray(vectors, dtype=stored_dtype),
            ids=index.ids,
            coarse_offsets=index.coarse_offsets.astype(np.int64),
            fine_offsets=index.fine_offsets.astype(np.int64),
            fine_per_coarse=index.m,
            gamma=gamma,
            residual_sketch=residual,
            bitplane=True,
        )
    if tiered:
        sizes = np.diff(index.fine_offsets)
        nonempty = sizes > 0
        cell_of_row = np.repeat(np.arange(len(sizes)), sizes)
        cent_z = ((index.fine_centroids - mean) @ proj.T).astype(np.float32)
        fine_shape = allocate_tiered(cent_z[nonempty].var(0), fine_budget_bytes)
        fine, cent_hat = sq_tiered(cent_z, fine_shape, fit_mask=nonempty)
        fdims = sum(fine_shape)
        # Fine-cell residual e = z - c_hat (if sketch spans beyond fdims, c_hat is 0 there)
        e = z.copy()
        e[:, :fdims] -= cent_hat[cell_of_row]
        sketch_shape = allocate_tiered(e.var(0), sketch_budget_bytes)
        sdims = sum(sketch_shape)
        sketch, e_hat = sq_tiered(e, sketch_shape)
        # Reconstructed z_hat = c_hat + e_hat; bias = ||c_hat + e_hat||^2 - ||c_hat||^2 + o_x^2
        # (equivalently ||e_hat||^2 + 2<c_hat, e_hat> + o_x^2)
        d_eff = max(fdims, sdims)
        o2 = np.maximum(norm2 - (z[:, :d_eff] ** 2).sum(1), 0.0) if d_eff < pca_dims else resid2
        overlap = min(fdims, sdims)
        cross = 2.0 * (cent_hat[cell_of_row, :overlap] * e_hat[:, :overlap]).sum(1)
        sketch_bias = (sketch.norm2 + cross + o2).astype(np.float32)
        sketch_resid = np.sqrt(o2).astype(np.float32)
        fine_rank_bias = fine.norm2
        if beta != 0.0:
            cent_full_n2 = ((index.fine_centroids - mean) ** 2).sum(1)
            mean_x_n2 = np.zeros(len(sizes), dtype=np.float32)
            mean_x_n2[nonempty] = np.add.reduceat(norm2, index.fine_offsets[:-1][nonempty]) / sizes[nonempty]
            r2 = np.maximum(mean_x_n2 - cent_full_n2, 0.0)
            fine_rank_bias = (fine.norm2 + beta * r2).astype(np.float32)
        if timings is not None:
            timings.update(pca_s=pca_s, project_s=project_s, quantize_s=time.perf_counter() - clock)
        return dict(
            mean=mean,
            proj=proj,
            proj_offset=(proj @ mean).astype(np.float32),
            coarse_z=np.ascontiguousarray(((index.coarse_centroids - mean) @ proj.T)[:, :coarse_dims], dtype=np.float32),
            fine_codes=fine.codes, fine_lo=fine.lo, fine_step=fine.step, fine_bias=fine.norm2,
            fine_rank_bias=fine_rank_bias,
            sketch_codes=sketch.codes, sketch_lo=sketch.lo, sketch_step=sketch.step,
            sketch_bias=sketch_bias,
            sketch_resid=sketch_resid,
            vectors=np.ascontiguousarray(vectors, dtype=stored_dtype),
            ids=index.ids,
            coarse_offsets=index.coarse_offsets.astype(np.int64),
            fine_offsets=index.fine_offsets.astype(np.int64),
            fine_per_coarse=index.m,
            gamma=gamma,
            fine_shape=fine_shape,
            sketch_shape=sketch_shape,
            residual_sketch=True,
        )

    sketch = sq4(z) if sketch_bits == 4 else sq2(z)
    fine = sq4((index.fine_centroids - mean) @ proj[:fine_dims].T)
    if timings is not None:
        timings.update(pca_s=pca_s, project_s=project_s, quantize_s=time.perf_counter() - clock)
    return dict(
        mean=mean,
        proj=proj,
        proj_offset=(proj @ mean).astype(np.float32),
        coarse_z=np.ascontiguousarray(((index.coarse_centroids - mean) @ proj.T)[:, :coarse_dims], dtype=np.float32),
        fine_codes=fine.codes, fine_lo=fine.lo, fine_step=fine.step, fine_bias=fine.norm2,
        sketch_codes=sketch.codes, sketch_lo=sketch.lo, sketch_step=sketch.step,
        sketch_bias=(sketch.norm2 + resid2).astype(np.float32),
        sketch_resid=np.sqrt(resid2).astype(np.float32),
        vectors=np.ascontiguousarray(vectors, dtype=stored_dtype),
        ids=index.ids,
        coarse_offsets=index.coarse_offsets.astype(np.int64),
        fine_offsets=index.fine_offsets.astype(np.int64),
        fine_per_coarse=index.m,
        gamma=gamma,
    )


def extra_bytes(arrays: dict) -> int:
    """Index memory beyond the raw float vectors (codes, centroids, per-vector terms, ids, offsets)."""
    return sum(v.nbytes for k, v in arrays.items() if isinstance(v, np.ndarray) and k != "vectors")


def make_router(arrays: dict, prefix_dims: int = 0, fine_used_dims: int = 0):
    """prefix_dims > 0 enables the two-pass sketch (search(..., refine=R)); 0 = single pass."""
    from hyperhull_native import HullRouter

    return HullRouter(**arrays, prefix_dims=prefix_dims, fine_used_dims=fine_used_dims)


def export(arrays: dict, queries: np.ndarray, gt: np.ndarray, out_dir) -> None:
    """Write router arrays + queries + ground truth as raw files for the standalone C++ bench."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {**{k: v for k, v in arrays.items() if isinstance(v, np.ndarray)},
              "queries": np.ascontiguousarray(queries, dtype=np.float32), "gt": np.ascontiguousarray(gt, dtype=np.int64)}
    lines = [f"fine_per_coarse {arrays['fine_per_coarse']}", f"gamma {arrays['gamma']}"]
    for name, a in tables.items():
        np.ascontiguousarray(a).tofile(out / f"{name}.bin")
        lines.append(f"array {name} {a.dtype} " + " ".join(map(str, a.shape)))
    (out / "meta.txt").write_text("\n".join(lines) + "\n")
