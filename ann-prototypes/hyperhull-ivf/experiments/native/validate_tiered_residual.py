"""Validate 64-byte inline-aux TieredQ residual sketch + 64-byte TieredQ fine centroids on DBpedia-1536.

Tests:
1. Fine-cell ranking (64 B/centroid):
   - current: 4-bit min-max PCA-128 (64 B)
   - clipped 4-bit PCA-128 + beta*r^2 (64 B)
   - TieredQ 64 B over PCA-256 (e.g. 4b*64 + 2b*128, 2b*256, greedy 64B) + beta*r^2
2. Member sketch precision (V needed to keep 99% of pool GT in top-V, 64 B total incl. 8 B fp32 aux):
   - current pass 1: abs4 min-max p128 (64 B + 12 B aux = 76 B)
   - current pass 1+2: abs4 min-max p256 (128 B + 12 B aux = 140 B)
   - TieredQ residual 56 B + 8 B aux = 64 B (exact single cache line!), greedy & fixed (n4, n2, n1) configs
"""

from pathlib import Path
import time
import numpy as np

from hyperhull_ivf.native_router import pca_basis
from hyperhull_ivf.two_stage import build_two_level_tieredq

DATA_DIR = Path.home() / "data" / "ann"
K = 10
PCA_DIMS = 256
# Gaussian-optimal clipped uniform spans (levels at mu +/- span*sigma)
SPAN = {1: 0.797885, 2: 1.494, 4: 2.55}
# Gaussian MSE of clipped uniform quantizer per bit width
DISTORTION = {0: 1.0, 1: 0.36338, 2: 0.1188, 4: 0.0115}


def allocate_blocks(variances: np.ndarray, budget_bytes: int, block: int = 32) -> tuple[int, int, int]:
    """Greedy TieredQ bit allocation in {0, 1, 2, 4} bits per `block`-dim group within `budget_bytes`."""
    n_blocks = len(variances) // block
    block_var = variances[: n_blocks * block].reshape(n_blocks, block).sum(1)
    bits = np.zeros(n_blocks, dtype=int)
    used_bits = 0
    budget_bits = budget_bytes * 8
    while True:
        best_gain, best_b, best_next = 0.0, -1, 0
        for b in range(n_blocks):
            cur = bits[b]
            if cur >= 4:
                continue
            nxt = 1 if cur == 0 else (2 if cur == 1 else 4)
            cost = (nxt - cur) * block
            if used_bits + cost > budget_bits:
                continue
            gain = block_var[b] * (DISTORTION[cur] - DISTORTION[nxt]) / (nxt - cur)
            if gain > best_gain:
                best_gain, best_b, best_next = gain, b, nxt
        if best_b < 0:
            break
        used_bits += (best_next - bits[best_b]) * block
        bits[best_b] = best_next
    return int((bits == 4).sum() * block), int((bits == 2).sum() * block), int((bits == 1).sum() * block), bits


def quantize_tiered(x: np.ndarray, bits_per_dim: np.ndarray) -> np.ndarray:
    """Clipped Gaussian-optimal uniform quantization per dim according to bits_per_dim in {0,1,2,4}."""
    out = np.zeros_like(x, dtype=np.float32)
    mu = x.mean(0)
    sd = x.std(0) + 1e-12
    for b in (1, 2, 4):
        idx = np.flatnonzero(bits_per_dim == b)
        if len(idx) == 0:
            continue
        levels = (1 << b) - 1
        span = SPAN[b]
        lo = mu[idx] - span * sd[idx]
        step = (2.0 * span * sd[idx]) / levels
        codes = np.clip(np.rint((x[:, idx] - lo) / step), 0, levels)
        out[:, idx] = lo + codes * step
    return out


def quantize_minmax4(x: np.ndarray) -> np.ndarray:
    lo = x.min(0)
    step = np.maximum(x.max(0) - lo, 1e-12) / 15.0
    return lo + np.clip(np.rint((x - lo) / step), 0, 15) * step


def cells_needed(scores: np.ndarray, gt_cells: np.ndarray, sizes: np.ndarray):
    order = np.argsort(scores, axis=1, kind="stable")
    rank = np.empty_like(order)
    rows = np.arange(len(order))[:, None]
    rank[rows, order] = np.arange(order.shape[1])[None, :]
    gt_rank = np.take_along_axis(rank, gt_cells, axis=1)
    gt_rank[~np.isfinite(np.take_along_axis(scores, gt_cells, axis=1))] = order.shape[1] + 1
    out = []
    for t in (0.90, 0.95, 0.99):
        need = np.sort(gt_rank, axis=None)
        F = int(need[int(np.ceil(t * need.size)) - 1]) + 1
        vec = float(np.cumsum(sizes[order], axis=1)[:, min(F, order.shape[1]) - 1].mean())
        out.append((F, vec))
    return out


def main() -> None:
    base_f16 = np.load(DATA_DIR / "dbp_base.npy", mmap_mode="r")
    queries = np.fromfile(DATA_DIR / "dbp_q.f32", dtype=np.float32).reshape(-1, base_f16.shape[1])
    gt_all = np.load(DATA_DIR / "dbp_gt.npy", mmap_mode="r")
    q_train, gt_train = np.ascontiguousarray(queries[:500]), np.ascontiguousarray(gt_all[:500, :K])
    q_test, gt_test = np.ascontiguousarray(queries[500:1000]), np.ascontiguousarray(gt_all[500:1000, :K])

    t0 = time.perf_counter()
    index, _ = build_two_level_tieredq(base_f16, 1024, 32, seed=42, n_threads=8, keep_f16=True)
    n = len(index.vectors)
    rng = np.random.default_rng(0)
    sample = np.asarray(index.vectors[rng.choice(n, 32768, replace=False)], dtype=np.float32)
    mean = sample.mean(0).astype(np.float32)
    proj = pca_basis(sample - mean, PCA_DIMS)

    z = np.empty((n, PCA_DIMS), dtype=np.float32)
    norm2 = np.empty(n, dtype=np.float32)
    for s in range(0, n, 65536):
        c = np.asarray(index.vectors[s : s + 65536], dtype=np.float32) - mean
        z[s : s + 65536] = c @ proj.T
        norm2[s : s + 65536] = (c * c).sum(1)
    print(f"Setup done in {time.perf_counter() - t0:.1f}s", flush=True)

    fine_offsets = index.fine_offsets
    sizes = np.diff(fine_offsets)
    nonempty = sizes > 0
    cell_of_row = np.repeat(np.arange(len(sizes)), sizes)
    row_of_id = np.empty(n, dtype=np.int64)
    row_of_id[index.ids] = np.arange(n)

    # Fine centroids in PCA-256 + cell RMS^2
    cent_z = (index.fine_centroids - mean) @ proj.T
    cent_full_n2 = ((index.fine_centroids - mean) ** 2).sum(1)
    # Compute cell RMS^2 = mean(||x - mean||^2) - ||c - mean||^2 (exact! since c is cell mean)
    mean_x_n2 = np.zeros(len(sizes), dtype=np.float32)
    mean_x_n2[nonempty] = np.add.reduceat(norm2, fine_offsets[:-1][nonempty]) / sizes[nonempty]
    r2 = np.maximum(mean_x_n2 - cent_full_n2, 0.0)

    coarse_z = ((index.coarse_centroids - mean) @ proj.T)[:, :64]
    zq_tr, zq_te = (q_train - mean) @ proj.T, (q_test - mean) @ proj.T
    qn2_tr, qn2_te = ((q_train - mean) ** 2).sum(1), ((q_test - mean) ** 2).sum(1)
    gt_cells_tr = cell_of_row[row_of_id[gt_train]]
    gt_cells_te = cell_of_row[row_of_id[gt_test]]

    # 1. Fine-cell ranking comparison (64 B / fine centroid, T=256 shortlist)
    print("\n=== 1. Fine-cell ranking (64 B/centroid, T=256 shortlist) ===")
    cent_var = cent_z[nonempty].var(0)
    n4f, n2f, n1f, bits_f_blk = allocate_blocks(cent_var, 64, block=32)
    bits_f_greedy = np.repeat(bits_f_blk, 32)
    print(f"Greedy 64B fine allocation: n4={n4f}, n2={n2f}, n1={n1f} (block bits={bits_f_blk.tolist()})")

    fine_variants = {
        "curr abs4 minmax p128 (64B)": quantize_minmax4(cent_z[:, :128]),
        "clipped4 p128 (64B)": quantize_tiered(cent_z[:, :128], np.full(128, 4)),
        "tiered 4b64+2b128 (64B)": quantize_tiered(cent_z[:, :192], np.array([4] * 64 + [2] * 128)),
        "tiered 2b256 (64B)": quantize_tiered(cent_z[:, :256], np.full(256, 2)),
        f"tiered greedy {n4f}/{n2f}/{n1f} (64B)": quantize_tiered(cent_z, bits_f_greedy),
        "exact fp32 p256": cent_z,
    }
    def coarse_mask(zq, T=256):
        cd = (coarse_z ** 2).sum(1)[None, :] - 2.0 * (zq[:, :64] @ coarse_z.T)
        top = np.argpartition(cd, T - 1, axis=1)[:, :T]
        m = np.zeros((len(zq), len(coarse_z)), dtype=bool)
        np.put_along_axis(m, top, True, 1)
        return np.repeat(m, 32, axis=1)

    mask_tr, mask_te = coarse_mask(zq_tr, 256), coarse_mask(zq_te, 256)
    best_fine_chat = None
    for name, chat in fine_variants.items():
        d_use = chat.shape[1]
        cn2 = (chat ** 2).sum(1)
        base_tr = np.where(nonempty & mask_tr, cn2[None, :] - 2.0 * (zq_tr[:, :d_use] @ chat.T), np.inf)
        base_te = np.where(nonempty & mask_te, cn2[None, :] - 2.0 * (zq_te[:, :d_use] @ chat.T), np.inf)
        res0 = cells_needed(base_te, gt_cells_te, sizes)
        # Tune beta on train
        best_beta = min((0.0, 0.25, 0.5, 0.75, 1.0, 1.25),
                        key=lambda b: cells_needed(base_tr + b * r2[None, :], gt_cells_tr, sizes)[2][1])
        resb = cells_needed(base_te + best_beta * r2[None, :], gt_cells_te, sizes)
        print(f"  {name:34s} b=0:    " + "  ".join(f"F={F:4d} v={v:5.0f}" for F, v in res0))
        print(f"  {'':34s} b={best_beta:<4.2f}: " + "  ".join(f"F={F:4d} v={v:5.0f}" for F, v in resb), flush=True)
        if name.startswith("tiered greedy"):
            best_fine_chat = chat

    # 2. Member sketch comparison (pool = top 1000 cells from greedy 64B fine + beta)
    print("\n=== 2. Member sketch precision (V to keep 95/99/100% of pool GT) ===")
    cn2 = (best_fine_chat ** 2).sum(1)
    fscore_te = np.where(nonempty & mask_te, cn2[None, :] - 2.0 * (zq_te @ best_fine_chat.T) + 0.75 * r2[None, :], np.inf)
    gt_rows_te = row_of_id[gt_test]
    pools = []
    for qi in range(len(q_test)):
        cells = np.argsort(fscore_te[qi], kind="stable")[:1000]
        pools.append(np.concatenate([np.arange(fine_offsets[c], fine_offsets[c + 1]) for c in cells]))
    print(f"Pool: mean {np.mean([len(p) for p in pools]):.0f} vecs, GT recall {np.mean([np.isin(gt_rows_te[i], pools[i]).mean() for i in range(len(pools))]):.4f}")

    e = z - best_fine_chat[cell_of_row]
    e_var = e.var(0)
    n4s, n2s, n1s, bits_s_blk = allocate_blocks(e_var, 56, block=32)
    bits_s_greedy = np.repeat(bits_s_blk, 32)
    print(f"Greedy 56B residual allocation: n4={n4s}, n2={n2s}, n1={n1s} (block bits={bits_s_blk.tolist()})")

    # Also check 60B (with fp16 aux)
    n4s60, n2s60, n1s60, bits_s60_blk = allocate_blocks(e_var, 60, block=32)
    bits_s60_greedy = np.repeat(bits_s60_blk, 32)
    print(f"Greedy 60B residual allocation: n4={n4s60}, n2={n2s60}, n1={n1s60} (block bits={bits_s60_blk.tolist()})")

    base_c = best_fine_chat[cell_of_row]
    sketch_variants = {
        "curr abs4 p128 (64+12=76B)": (quantize_minmax4(z[:, :128]), 128),
        "curr abs4 p256 (128+12=140B)": (quantize_minmax4(z), 256),
        "res2 p192+1b64 (56+8=64B)": (base_c + quantize_tiered(e, np.array([2] * 192 + [1] * 64)), 256),
        "res 4b32+2b128+1b64 (56+8=64B)": (base_c[:, :224] + quantize_tiered(e[:, :224], np.array([4] * 32 + [2] * 128 + [1] * 64)), 224),
        f"res greedy 56B ({n4s}/{n2s}/{n1s})": (base_c + quantize_tiered(e, bits_s_greedy), int((bits_s_greedy > 0).sum())),
        f"res greedy 60B ({n4s60}/{n2s60}/{n1s60})": (base_c + quantize_tiered(e, bits_s60_greedy), int((bits_s60_greedy > 0).sum())),
    }

    for name, (zhat, coded_dims) in sketch_variants.items():
        d_use = zhat.shape[1]
        # Exact residual norm outside the coded dims
        # If greedy has 0-bit blocks, zhat is still full 256 (those dims equal base_c); o_x is outside 256
        o_x = np.sqrt(np.maximum(norm2 - (z[:, :d_use] ** 2).sum(1), 0.0))
        best = None
        for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
            ranks = []
            for qi, pool in enumerate(pools):
                zq = zq_te[qi, :d_use]
                o_q = np.sqrt(max(qn2_te[qi] - float(zq @ zq), 0.0))
                est = ((zhat[pool] - zq) ** 2).sum(1) + o_x[pool] ** 2 - 2.0 * gamma * o_q * o_x[pool]
                rk = np.empty(len(pool), dtype=np.int64)
                rk[np.argsort(est, kind="stable")] = np.arange(len(pool))
                ranks.extend(rk[np.isin(pool, gt_rows_te[qi])].tolist())
            ranks = np.sort(ranks)
            need = [int(ranks[int(np.ceil(t * len(ranks))) - 1]) + 1 for t in (0.95, 0.99, 1.0)]
            if best is None or need[1] < best[1][1]:
                best = (gamma, need)
        gamma, need = best
        print(f"  {name:34s} g={gamma:.2f}  V@0.95={need[0]:4d}  V@0.99={need[1]:4d}  V@1.00={need[2]:5d}", flush=True)


if __name__ == "__main__":
    main()
