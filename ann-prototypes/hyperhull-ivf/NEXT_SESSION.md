# Follow-up prompt (paste into a new Claude Code session in this repo)

Continue the hyperhull-ivf experiment. Read `CLAUDE.md` first (findings + layout), then this file.

**Hard rule:** run ALL compute on host `hartmut` (36 cores, 62 GB, i9-7980XE Skylake-X). The local laptop has
~6 GB free and crashed once. Locally only edit files, then sync and run remotely (remote shell is zsh: split
lists with `${=VAR}`):

```bash
rsync -az --exclude .venv --exclude __pycache__ --exclude .cache --exclude native/build --exclude .git \
  ~/projects/TieredQ/ann-prototypes/hyperhull-ivf hartmut:projects/playground/
ssh hartmut 'cd ~/projects/playground/hyperhull-ivf && uv sync -q && ...'
```

## Status (2026-11-30): HyperHull (FP16 rerank) — FastBuild + Bit-Plane 2→4-bit Residual Sketches + FP16 Rerank
Process-isolated local comparison (`experiments/native/bench_fair.py`, 8-core i7-8550U AVX2+FMA+F16C, 100k DBpedia-1536, Q=500):
| Method | Build (s) | Peak RAM | Query RAM | R≥0.95 (1t / 8t) | R≥0.99 (1t / 8t) |
|---|---:|---:|---:|---:|---:|
| **HyperHull (FP16 rerank)** | **5.76** | **878 MB** | **403 MB** | **71.4 µs / 41.8k q/s** | **154.7 µs / 19.7k q/s** |
| FAISS IVF-PQ192x4fs+Refine | 8.07 | 1,269 MB | 705 MB | 159.8 µs / 12.2k q/s | 388.8 µs / 5.2k q/s |
| FAISS IVF-RaBitQ1fs+Refine | 8.12 | 1,290 MB | 720 MB | 375.8 µs / 5.5k q/s | 1,163.9 µs / 1.9k q/s |
| FAISS RR+IVF-RaBitQ1fs+Refine | 19.44 | 1,965 MB | 841 MB | 497.4 µs / 4.0k q/s | 1,205.5 µs / 1.7k q/s |
| FAISS RR+IVF-RaBitQ4fs+Refine | 27.48 | 1,964 MB | 931 MB | 783.8 µs / 3.2k q/s | 1,477.7 µs / 1.4k q/s |
| Annoy (100 trees) | 28.35 | 1,420 MB | 822 MB | 6,606.8 µs / 320 q/s | 18,521.4 µs / 130 q/s |

Full DBpedia-1536 (305k, 8 thr): build **13.58 s** (3.35× vs baseline `45.55 s`, 4.57× vs FAISS `62.10 s`), peak RSS **2.47 GB** (−56%),
1-thr latency **49.3 / 70.2 / 186.1 µs** @ R≥0.90/0.95/0.99 (**2.10–2.34×** faster than FAISS PQ192x4fs).
Full details + SIFT-100k/1M and GloVe-100k/1.18M tables in `CLAUDE.md`.

Completed (all passing `experiments/native/check_router.py`):
- Native FP16 exact rerank (`l2sq_f16` AVX2+F16C / AVX-512), accepting FP16/FP32 in `HullRouter` and `build_router`.
- Hot-path fixes: prime `kStride=17` in `select_about`, 8-bit radix non-mutating `kth_key`, `kQueryBlock=64`, direct
  layout-order `fine_codes_`/`fine_bias_`, `expand()` hop-2 dedup (`kExpandedBit`) + sliding prefetch (`kExpandAhead=12`) + 4-row SIMD.
- Bit-plane nested TieredQ (`bitplane=True, residual=True`): 32 B 2-bit MSB Pass 1 (`U2Weights128`, −47% DRAM) →
  exact Gaussian-clipped 4-bit PCA-256 Pass 2 (0 extra total bytes).
- All-C++ streaming PCA-first `FastBuild` (`cpp/builder.hpp/.cpp`) + `build_graph_from_z` (clusters coarse+fine directly
  in PCA space, skips re-projection during graph build, frees intermediates zero-copy).

## Next opportunities (when hartmut is back / for next iteration)
1. **Low-dim / non-multiple-of-32 support (e.g. GloVe-100)**: eliminate 100→128 zero-padding and skip 8 B `p1_aux` `resid`
   when `pca_dims == D` (cuts GloVe Pass-1 bytes from 40 B → 28 B/vec, closing the 100k GloVe gap vs FAISS PQ50x4fs).
2. **FP16/int8 rerank store compression (TieredQ codec)** for billion-scale / SSD-backed rerank.
3. **Adaptive `expand_exact`** (early-stop exact graph evaluations when sketch lower bound exceeds current k-th distance).
4. **Full-scale validation on hartmut** (36 cores, 62 GB) on full DBpedia-305k, SIFT-1M, GloVe-1.18M, and 10M+ datasets.

## Tooling (all on hartmut)
- Standalone bench: `cd native && g++ -std=c++20 -O3 -g -march=native bench/hullbench.cpp cpp/router.cpp -o ~/hullbench`
  `HH_PREFIX_DIMS=128 taskset -c 20 ~/hullbench ~/hullexport256 3 T,F,V,R[,G] ...` → recall, µs/query, stage µs
  (project, coarse, fine, sketch = pass 1 + its selection, refine = pass 2, rerank). `HH_SAME_QUERY=1` = cache-hot
  compute floor (any value, even empty, enables it). `HH_FINE_DIMS=64` ranks fine cells on 64 dims.
- Exported indexes: `~/hullexport256` (m32, PCA-256, 4-bit; reference), `~/hx_m{16,32}_p256_b{2,4}`.
- Python on an export: `uv run python experiments/native/bench_export.py ~/hullexport256 128 T,F,V,R ...`
- Correctness: `uv run python experiments/native/check_router.py` (exhaustive = brute force,
  single and two-pass, threads equal). Selector microbenches: `select_bench.cpp`, `select_parts.cpp` there.
- Profiling: `perf record -F 4999` + `perf report --sort sym|srcline`; no call graphs available.

## What is known (do not redo)
- Single core is limited by ~12 line-fill buffers: scattered ~2 KB reads reach ~8 GB/s, FAISS's long lists ~13.
  Prefetch hint/distance (also per-record in pass 1), gap-merging, streaming top-n: no gain.
- Cell-level hulls cannot approach the oracle in 1536-d (directional spread carries no signal; see CLAUDE.md).
  Only free win at cell level: + β·r² in the fine bias (needs accurate, e.g. PCA-256, fine centroids).
- Graph: self-search graphs miss the hard neighbours; reverse edges fix most of it. Rebuild-with-expansion and
  extra NN-descent rounds are not worth their build time.

## Next steps (in order)
Done: graph in Python bindings (`HullRouter.build_graph`, `search(..., hops, expand_from, expand_k, expand_exact)`),
parallel reverse-edge merge, graph checks in `check_router.py` (all pass), end-to-end bench above.
1. ~~Build time~~ done (CLAUDE.md "Build time"): eigh PCA + TieredQ e-means partition, 38 s → ~9 s wall on a
   loaded host (186 CPU-s vs 655), equal recall. Next if needed: projection/quantize in C++, graph self-search
   (2.2 s) params, then the TieredQ codec for the exact-rerank store (recall per RAM; full vectors on SSD).
2. **Cheaper expansion**: exact distances dominate (E per hop × ~0.6 µs); try sketch-only first hop + one exact
   round, expand_exact adaptive (stop when sketch score > current kth bound).
3. **Residual 2-bit PCA-256 sketch** (validated: 64 B, V@0.99 80 vs 200 for current pass 1) → likely drops
   pass 2 and helps expansion scoring. Needs `native_arrays` change + re-export.
4. **Fine ranking**: β·r² in fine bias + two-stage fine ranking (128 → 256 dims on survivors), validated −30% vectors.
5. Memory: graph k=8 or delta-coded ids; sketch aux as fp16.

## Later
- Memory (46 MB vs 36 MB): sketch bias/residual as fp16, or PCA-192 sketch.
- Repeat on GloVe / another dataset and a non-Skylake-X CPU (AVX-512 licence effects differ).
