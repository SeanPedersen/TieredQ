# hyperhull-ivf

Experiment: can "hyper-hull" summaries (outer bounds / shape sketches) make IVF search cheaper
than plain centroid routing at equal Recall@10? Python 3.12 + uv, numpy; faiss-cpu + scipy (dev).

## Run
- `uv run hyperhull-ivf [glove100k|glove|dbpedia|synthetic]` – IVF heuristic routers, cell hulls, VA hulls (cost model)
- `uv run hyperhull-bench [method ...]` – vs FAISS on GloVe-100k: recall vs cost & wall time, build s, index MB, build peak MB.
  Each method runs in its own subprocess (clean peak RSS). Results → `.cache/bench_results.json`.
- Fast iteration lab: `experiments/lab/lab.py [estimator-prefix ...]` (dataset caches are written next to it)
  – 8 neighbouring GloVe k-means clusters (~2.9k vectors), cells = clusters or ~33-vector blocks,
  estimators scored vs oracle (true min) on held-out queries; params tuned on a train split.

- `uv run hyperhull-native-bench [n_coarse] [m] [n_queries]` – C++ hull router (± k-NN graph expansion) vs FAISS IVF-PQ4fs+refine, wall time.

## Native kernel (`native/`, uv workspace member `hyperhull-native`)
C++20 + nanobind, built by scikit-build-core on `uv sync` (`-O3 -march=native`, 256-bit AVX2+FMA+F16C kernels;
512-bit only with `-DHH_AVX512` – on Skylake-X they drop the core to the lowest turbo licence and lose).
`cpp/kernels.hpp` SIMD kernels (AVX2+F16C `l2sq_f16`, register-pinned 2-bit `U2Weights128`, 4-bit `U4Weights<NB>`,
unified mixed-tier 4/2/1-bit `TieredWeights<N4,N2,N1>`, K-blocked 6×16 projection GEMM micro-kernel) ·
`cpp/select.hpp` top-n selection (8-bit MSB radix select + non-mutating `nth_element`, prime `kStride=17` in
`select_about` to avoid phase-locking on `m=32` chain-ordered blocks, branchless SIMD `positions_at_most`) ·
`cpp/router.hpp/.cpp` search: 64-query block projection + coarse GEMM → coarse top T → fine top ≈F → sketch pass 1 →
pass 2 on top `refine` → exact FP32 or FP16 rerank of top V → optional k-NN graph expansion (`expand()` deduplicates
hop-2 seeds via `kExpandedBit`, uses sliding `kExpandAhead=12` prefetch window and 4-row SIMD scoring).
Supports three sketch/fine modes: legacy 4-bit prefix/suffix, single-pass 64 B inline-aux TieredQ residual, and
**bit-plane nested TieredQ** (`bitplane=true`, `residual=true`, default in `build_router`): splits Gaussian-clipped
4-bit PCA-256 codes (`c = 4·c_hi + c_lo`, `fine_span=2.55`, `sketch_span=2.40`) into 32 B 2-bit MSBs scanned in
Pass 1 with `U2Weights128` (−47% Pass-1 DRAM traffic: 40 B/vec vs 76 B/vec) + 96 B Pass-2 suffix recovering exact
4-bit clipped PCA-256 with 4-row SIMD (zero extra total storage). `fine_codes_` / `fine_bias_` stored directly in
layout `pos = slot·m + k` order. `build_graph_from_z` skips 1536→256 re-projection during graph build and merges
reverse edges deterministically via parallel atomic CSR.
`cpp/builder.hpp/.cpp` `FastBuild` (Python `hyperhull_native.build_router(...)`): all-C++ streaming PCA-first builder —
computes partial top-`pca_dims` PCA (`ssyrk_` + `dsyevr_`) directly from FP16 or FP32 input (no FP32 copy), projects
in 8,192-row slabs, runs two-level TieredQ e-means coarse + fine clustering **directly in PCA space** (6× fewer FLOPs
on 1536-d and tighter routing Voronoi cells), reorders vectors + Gaussian-clipped 4-bit quantizes in parallel, constructs
`HullRouter` zero-copy, builds the 16-NN reverse-edge graph via `build_graph_from_z`, and frees build intermediates.
Compiled with TieredQ's flags (`-march=x86-64`, `-ffp-contract=off`) alongside `cpp/partition.cpp`.
`cpp/cell_graph.hpp/.cpp` opt-in cell-batched graph candidates (`build_router(..., graph_cells=True)`, GH #67 negative
result, see below) + `Router::build_graph_from_candidates` (exact rerank + shared reverse-edge `merge_graph`).
`cpp/bindings.cpp` `HullRouter` (accepts FP32 or FP16 vectors; `stored_ids()` = stored row → original id), `make_router`,
`build_router`, `Partition`.
`native/bench/hullbench.cpp` standalone bench on an exported index (`T,F,V,R` args, env HH_PREFIX_DIMS).
Rebuild after C++ edits: `uv sync` (cache-keys watch cpp/**). Exclude `native/build` when rsyncing.

Data: `~/data/ann` (glove_base.npy 1.18M×100, dbp_base.npy 305k×1536 f16, query .f32 files).
GloVe-100k subset + ground truth cached in `.cache/glove100k.npz`.

## Layout (`src/hyperhull_ivf/`)
- `__init__.py` experiment runner · `bench.py` FAISS benchmark + error-ball method
- `data.py` synthetic data · `real_data.py` GloVe/DBpedia loaders
- `ivf.py` k-means + contiguous lists (chunked, memmap-friendly)
- `routers.py`/`summaries.py` heuristic list ranking · `evaluate.py` cached top-K, curves, cost interpolation
- `hulls.py` sound cell hulls (PCA box × ring × sphere; shared-subspace block hulls)
- `two_stage.py` two-level k-means index (coarse-major, fine-minor; `trainer="faiss"` Lloyd or `"tieredq"` native e-means) · `combined_router.py` cost-model sweep of the
  combined hull router · `faiss_full.py` FAISS PQ4fs baseline (cost model) · `native_router.py` export to C++
  arrays (4-bit packed codes) · `native_bench.py` wall-time C++ router vs FAISS
- `bounded_search.py` two-level cell-hull search · `va_search.py` per-vector SQ-box hulls · `tightness.py` bound diagnostics

## Experiments (`experiments/`, run with `uv run python experiments/<dir>/<script>.py` from this folder)
- `experiments/native/` C++ router tooling: `check_router.py` (correctness incl. graph, FP16, TieredQ residual,
  bit-plane nested, `build_router`), `bench_fair.py` (process-isolated 6-index benchmark: build time, peak build RAM,
  query RAM, 1-thr µs, N-thr QPS at fixed recalls), `bench_datasets.py` (full-scale DBpedia/SIFT/GloVe), `bench_local.py`,
  `validate_tiered_residual.py`, `graph_probe.py` (build stats + graph recall@16 vs exact on 2k sampled rows per
  build_router config), `sweep_build.py` (bench_fair frontier per build config; `bench_fair.py --hh '<json>' --tag t`
  overrides build_router args), `export_index.py` / `bench_export.py` (standalone-bench exports),
  `rank_gap.py` / `rank_tune.py` (fine-cell ranking gap to the hull oracle),
  `graph_gap.py` / `sketch_gap.py` (member-level idea validation), `sweep_graph.py` (hullbench frontier sweeps),
  kernel / selector microbenches (`*.cpp`).
- `lab/lab.py` fast estimator lab · `diag/` early bound / margin diagnostics.

## Cost model
total = routing (L) + codes scanned × code_bits/32·D + exact float distances. Wall time is single-thread;
Python reference loops (va*, errball re-rank) are not speed-comparable with FAISS C++.

## Findings (2026-11-19, GloVe-100 100k unless noted)
- Heuristic list re-ranking (hull points, PCA box, sphere) ≈ centroid ordering; routing overhead makes it worse.
- Cell-level hulls do not work in high intrinsic dim: a prunable cell's nearest member is only ~1.15× the
  10th-NN distance (synthetic: 1.66×), so a sound cell bound would need ≥87% tightness; ours reach 0.4–9%.
  Approximate cell hulls (Gaussian/ellipsoid/union-of-balls/global-PCA box, vertices, point-min up to R=32)
  close ≤20% of the oracle gap. Flat GloVe spectrum → NN decision lives outside top PCA dims.
- Per-vector hulls work: SQ4 boxes (sound, exact at eps=0) reach R≥0.99 at ~15% of IVF-Flat cost (model),
  but FAISS IVF-SQ4+refine is equivalent and its non-SIMD scan is slower in wall time than IVF-Flat.
- FAISS IVF-PQ4 fast-scan + refine is the real bar (R≥0.99 at ~0.18 ms/query).
- Error-ball hull on IVF-PQ4 (store ||x - x̂|| per vector): sound ball too loose (re-ranks ~95% of pool);
  probabilistic ball (τ σ, RaBitQ-style) at τ=4 keeps recall (0.999 vs 1.0) with 2.4× fewer re-ranks.

## Build time (2026-11-20, `experiments/native/build_compare.py`, full DBpedia-1536 305k, 1024×32, 32 threads)
hartmut was shared with another session: compare CPU seconds (process, all threads, `OMP_WAIT_POLICY=PASSIVE`),
ABBA order. Wall s / CPU s:
- PCA by SVD of the 50k sample was the largest stage: 57 s / ~1100 CPU-s → scatter GEMM + `eigh` (`pca_basis`):
  3–4 s, identical recall.
- Partition FAISS Lloyd 31 s / 519 CPU-s → TieredQ e-means 3–6 s / 66–73 CPU-s (coarse ~2.5–5 s, fine 0.4–0.8 s).
- Total without graph: 37.7 s / 655 CPU-s (FAISS + eigh) → 8.8–15 s / 186–222 CPU-s (TieredQ + eigh); peak RSS 7.7–7.8 GB both.
- Recall at the frontier configs (+16-NN graph, 500 test queries), FAISS 0.9006 / 0.9508 / 0.9900 vs TieredQ seeds
  42 / 1 / 2: 0.9058 / 0.9052 / 0.9036 · 0.9512 / 0.9484 / 0.9530 · 0.9888 / 0.9904 / 0.9912 (means 0.9049 / 0.9509 /
  0.9901): equal or better. Query CPU µs equal (same configs, same cell sizes).
- Fine e-means one list after another: 136 s (1024 tiny parallel regions) → one list per thread: 0.4 s.
- TieredQ IVF-Flat `knn_graph` as expansion graph loses: nprobe 8 / 16 / 32 → graph recall 0.879 / 0.925 / 0.956 in
  10 / 15 / 25 s, +graph R@0.99 config 0.9858 / 0.9866 / 0.9872 vs self-search + reverse edges 0.934 in 2 s → 0.990
  (scores fp32 1536-d rows; reverse edges matter more than graph recall). It also held a 1.17 GB FP32 copy.
- Remaining build: graph 2.2 s, PCA 3–4 s, projection 1.3 s, quantize 0.7 s, coarse 2.5 s.

## Findings – DBpedia OpenAI-1536 100k (`hyperhull-bench --dataset dbpedia100k`, lab with HULL_LAB_DATA=dbpedia)
- FAISS IVF-PQ4fs+refine dominates (R≥0.99: ~107 exact + 25.6k 4-bit codes). Our per-vector hulls lose here
  (VA4: 365 exact + 19.3k codes; error-ball re-ranks its whole 1000 pool) – bounds too loose vs tiny NN gaps.
- All IVF methods must touch ~17k vectors/codes for R≥0.99 → list selection is the shared bottleneck.
- Cell-level hulls *do* have headroom on DBpedia (anisotropic text embeddings), unlike GloVe:
  8 close clusters, prune@R≥0.99 (oracle-kth threshold): oracle 0.81, centroid 0.17,
  shrunk sphere (||q-c|| - 0.4·rms)^2 0.60 (cost 1/cell), PCA-16 point-min approx 0.69.
  At ~34-vector blocks centroid is already 0.74 (oracle 0.93); best PCA-16 point sketch 0.76.
  Sound cell bounds (box×ring, sphere) still prune ≈0.
- Progressive validation (`hyperhull-prune dbpedia100k [n_lists]`, running kth, params tuned on 100 train
  queries, scored on 100 test queries) – the lab gains do NOT survive:
  256 lists, R≥0.99 total: fixed IVF 16.6k, adaptive IVF 16.5k, shrunk sphere (tuned α=0 → same), PCA-16 sketch 21.0k.
  1024 lists: fixed IVF 8.8k (finer lists help IVF itself), adaptive 11.9k, shrunk sphere α=0.6 16.4k
  (train looked better: overfit), PCA-16 sketch 25.5k. Lab "prune@R" used the true kth, which flatters
  calibrated estimators; with a running kth, centroid ordering is as good or better.

## Hull routing: clusters scanned to reach recall (`hyperhull-route`, `hyperhull-cluster`)
Metric: scan clusters in hull-score order; **vectors scanned** (fair across unequal cell sizes) and
total = vectors + routing distances, for Recall@10 (1000 DBpedia queries,
params tuned on 500, scored on 500; 256 cells). Heavy runs go to host `hartmut` (36 cores, 62 GB):
rsync the project (exclude .venv/.cache), data in ~/data/ann, `.cache/dbpedia100k.npz` already there.
- k-means 256: oracle 4.0 / 6.0 clusters @R≥0.95/0.99, centroid 13.5 / 59.5.
- **Sub-ball hull** (hull = cluster's own finer k-means, m balls; est = min distance to a sub-centroid, alpha=0):
  m=8: 12.0 / 44.2, m=32: 10.8 / 36.2 (−39% clusters @0.99). Routing cost L·m (checked: shortlist variant).
- Cheap sub-ball routing: shortlist (sub-ball check only on the T nearest centroids) + sub-centroid distances
  in an r-dim PCA space of the sub-centroids. Total (vectors + routing) @R≥0.95 / 0.99, centroid = 6182 / 25670:
  T=128,m=32 full-dim 9248 / 20766; pca128 T=128 5854 (−5%) / 20331 (−21%); pca256 T=128 6044 / 18868 (−26%).
  m=64/128 scan fewer vectors but routing outweighs it. Centroid ordering still wins @R≥0.90.
- **Full scale, two-stage k-means** (`hyperhull-twostage 1024 500` on hartmut; 305k, 1024 coarse × m fine):
  scan *fine cells* ranked by fine-centroid distance (PCA-r space) inside the T nearest coarse cells.
  Total (vectors + routing) @R≥0.90 / 0.95 / 0.99; flat IVF-1024 = 4138 / 8764 / 32922:
  1024×32 pca128 T=64: 2494 / 4567 / 23374;  pca256 T=128: 2949 / 4380 / 15133;  pca256 T=256: 3626 / 5020 / 13234.
  (−40% / −50% / −60%). Ranking whole coarse cells by sub-balls (B) gains little; the win is fine-cell scanning.
  Headroom: oracle-fine needs only 113 / 129 / 150 vectors; we scan ~1000 / 2400 / 10600 → routing now
  dominates at R≤0.95 and fine-centroid order is ~18× off the oracle at R≥0.95.
- **Combined hull router** (`hyperhull-combined 1024 32 1000` on hartmut, ~2.5 min): query projected once
  to global PCA-256; coarse centroids (r dims) → T coarse shortlist → fine centroids → top F fine cells →
  per-vector s-dim sketch (+ residual-norm term, γ) → exact scan in sketch order. Config tuned on 500 train,
  reported on 500 test queries. Total (vectors + routing), flat IVF-1024 → combined:
  R≥0.90: 4233 → 506 (59 vec + 447 routing; T=32 F=128 s=128 γ=0.5)
  R≥0.95: 9140 → 873 (204 + 669; T=64 F=256 s=128)
  R≥0.99: 32650 → 3384 (351 + 3033; T=256 F=2048 s=128)   ≈ −88…−90%. Vectors scanned ≈ fine-cell oracle.
  v2 (quantized sketch, per-dim uniform SQ, exact residual norm): 4-bit sketch → 386 / 540 / 1547
  (R≥0.90 / 0.95 / 0.99; 69 / 87 / 384 vectors scanned). 8-bit: 395 / 661 / 1783.
  Ball-shaped hulls (shrink by cell rms, coarse β, fine α) tuned to 0 → no gain over centroids.
  v3 (fine centroids 4-bit SQ in PCA space, coarse in 64 dims): **268 / 363 / 952** (53 / 102 / 430 vectors +
  215 / 261 / 522 routing). Smaller sketches (32/64 dims), two-pass sketch (32→128 on top P) and adaptive
  stopping (est ≤ c·est_K) were never selected → no gain. Routing floor now: query projection (128 dims = 128)
  + coarse 43 + fine ~85 + sketch reads ~200 at R≥0.99. Oracle (vectors only, zero routing) 129 / 157 / 214.
- **Wall time, end-to-end, router + 16-NN graph vs FAISS** (2026-11-20 session 2, `hyperhull-native-bench`, fresh
  index, both single-thread on core 20, 500 test queries): µs/query router / router+graph / FAISS IVF1024,PQ192x4fs,Refine(Flat)
  R≥0.90 68 / **55** / 84 (1.52×) · R≥0.95 100 / **83** / 135 (1.62×) · R≥0.99 321 / **234** / 370 (1.58×).
  32 threads q/s: router+graph 110k / 109k / 50k vs FAISS 50k / 43k / 21k (2.2–2.6×).
  Build: router 38 s + graph 1.9 s (32 thr) vs FAISS 7 s; extra memory 46 + 19 MB vs 36 MB.
  Graph configs: R≥0.90 T=16 F=50 V=20 R=150 H=1 P=10 E=5 · R≥0.95 T=32 F=100 V=30 R=200 H=2 P=20 E=10 ·
  R≥0.99 T=256 F=1000 V=60 R=400 H=1 P=30 E=20 (expand_k=16).
- **Wall time, C++ router vs FAISS IVF1024,PQ192x4fs,Refine(Flat)** (session 1, before graph / kernel work; `hyperhull-native-bench`,
  hartmut, single thread pinned to one core, both swept on the same 500 test queries): µs/query
  R≥0.90 74 vs 85 (1.14×), R≥0.95 102 vs 136 (1.33×), R≥0.99 350 vs 367 (1.05×); 32 threads ~1.5× FAISS q/s.
  Router config @0.99: T=256 F=1792 V=120 R=800, PCA-256 sketch, prefix 128. Build 25 s vs 7 s; extra memory
  46 MB vs 36 MB. FAISS IVF-Flat needs 2.3 / 3.3 / 12.7 ms at the same recalls.
  What mattered (Skylake-X, single core ≈ 12 line-fill buffers ⇒ ~8 GB/s on scattered ~2 KB reads vs ~13 GB/s
  for FAISS's long lists): two-pass prefix sketch (−30% sketch stage), fast selection (was ~25% of query time:
  64-bit div, nth_element), bitmap instead of sorts, projection/coarse as GEMM (20→12 µs), AVX2 not AVX-512,
  chain-ordered layout (−4…9%). No effect / worse: prefetch hints & distance, merging nearby cells into longer
  reads (gap), streaming top-n selector, 2-bit sketch, m=16, 64-dim prefix, 64-dim fine ranking (≈ neutral).
- **FAISS IVF1024,PQ192x4fs,Refine(Flat), full 305k** (`hyperhull-faiss-full`, same test queries/cost model):
  total 1144 / 1262 / 1964 (exact 40 / 80 / 320). Combined 4-bit router: −66% / −57% / −21%.
  Caveat: cost model only (no wall time); FAISS fast-scan is SIMD-optimized, our router is a Python model.
- **Fine-cell ranking gap to the hull oracle** (2026-11-20, `experiments/native/rank_gap.py
  ~/hullexport256` + `rank_tune.py`, full 305k, 1024×32; train = queries 0–499, test = export queries; ranking
  only, every member of a scanned cell counts). Vectors scanned for R≥0.90 / 0.95 / 0.99 (test):
  router (4-bit PCA-128 fine, T=256) 1189 / 3015 / 16065 · same, no shortlist 1189 / 2988 / 12732 ·
  4-bit PCA-256 cell means 990 / 2504 / 10440 · exact full-dim centroid 1024 / 2318 / 10338 · **oracle 119 / 135 / 151**.
  + β·r² (cell rms², free: folds into fine bias), β tuned on train: full-dim centroid 705 / 1879 / 7559;
  4-bit PCA-256 T=256 889 / 2433 / 11225 (T=1024: 877 / 2383 / 9699); 4-bit PCA-128 (current) only 1084 / 2904 / 14880.
  Directional spread (iso d·rms, anisotropic σ_c(u)·d from per-cell PCA-256 variance, ×√(2 ln n)) tunes to α=0:
  σ_c(u)/rms is 0.055 for GT cells vs 0.056 for peers — members' offsets are ~orthogonal to q−c in 1536-d, so no
  cell summary sees which members lean toward the query. GT-cell centroid rank pct 50/90/99 = 3 / 63 / 682:
  the R≥0.99 tail is per-member, only a member-level scan finds it. Cell hulls are capped at ~50× the oracle here.
- **Member-level ideas validated** (2026-11-20, ranking-only, test queries, `experiments/native/`):
  `graph_gap.py` (exact 32-NN graph, `~/hullexport256/knn32.npy`): scan top F0 cells (router order), take best P
  found (exact), add their k-NN (1–2 hops). Recall / vectors touched vs plain router 1189 / 3015 / 16065 @0.90/0.95/0.99:
  F0=25 P=10 k=16 1 hop 0.906 / 428; F0=25 P=30 k=32 2 hops 0.965 / 757; F0=200 P=30 k=32 2 hops 0.987 / 2862;
  F0=400 P=30 k=16 2 hops 0.990 / 5294 (≈3–4× fewer vectors; top-P by exact distance is optimistic).
  `sketch_gap.py` (pool = top 1265 router cells, V to keep 0.99 of pool GT, best γ): abs4 p128 64 B (current pass 1)
  200; abs2 p128 32 B 350; res4 p128 64 B 163; res2 p128 32 B 261; **res2 p256 64 B 80**; abs4 p256 128 B 45.
  Residual = SQ of z − ĉ (4-bit PCA-256 cell mean), per-dim clipped uniform (2-bit levels ±0.5σ, ±1.5σ).
- **Graph expansion in C++, wall time** (2026-11-20, `hullbench` T,F,V,R,G,H,P,K,E + `sweep_graph.py`, core 20,
  500 test queries, best of ~1800 configs). µs/query @R≥0.90 / 0.95 / 0.97 / 0.99:
  plain 68 / 106 / 190 / 299 · exact 32-NN graph (FAISS flat, ~5 min build) 52 / 75 / 111 / 206 ·
  self-built 16-NN graph (`build_graph` = router self-search 64,128,60,400, 1.8 s on 32 threads, recall 0.91 vs
  exact) 57 / 90 / 132 / 291 → graph quality decides R≥0.99. Self-search graph recall vs build time (32 thr):
  16,32,30,200 0.79 / 0.85 s · 32,64,40,300 0.86 / 1.1 s · 64,128,60,400 0.91 / 1.8 s · 128,256,100,800 0.95 / 3.4 s.
  Expansion cost ≈ exact distances of E per hop (~0.6 µs each); E=40 vs 20 no recall gain.
  A self-search graph misses exactly the "hard" neighbours the expansion needs (correlated errors). Fixes
  (graph recall / build on 32 thr / µs @R≥0.99 in a fine T=256 sweep; plain 299, exact graph 208):
  plain 0.912 / 1.8 s / 279 · NN-descent round fanout 8 (`refine_graph`) +0.02 recall per 0.8 s ·
  rebuild with expansion (2nd self-search using the graph) 0.93–0.94 / 3.2–4.3 s, no better ·
  **reverse edges** (`build_graph(..., reverse_edges=true)`: r found c ⇒ r offered to c) 0.938 / 2.1 s / **230**;
  + refine 0.958 / 3.1 s / 225; search 128,256,100,800 + reverse + refine 0.978 / 4.6 s / 222.
  **Frontier with the 2.1 s reverse-edge graph** (wide sweep): 53 / 81 / 117 / 230 µs @R≥0.90 / 0.95 / 0.97 / 0.99
  vs plain 69 / ~100 / 189 / 299 (FAISS IVF-PQ4fs+refine earlier: 85 / 136 / – / 367). Graph memory +20 MB (k=16 u32).
- Gaussian hull (local PCA-8, κ=1.25): 13.0 / 48.3. Shrunk sphere = centroid (α→0). Local PCA box,
  global PCA-16 sketch: worse than centroid.
- Hull-native partitions lose to k-means: balanced PCA hyperplane tree (centroid 34.3 / 89.3, exact polytope
  bound 76 / 175 — huge polytopes in 1536-d), greedy k-center (unbalanced 1–3107; sub-ball m=32 19.2 / 53.8).

## FastBuild + Bit-Plane Nested TieredQ + FP16 Rerank (2026-11-30, local i7-8550U, 8 cores, AVX2+FMA+F16C)
Implemented and empirically validated every bottleneck from GH issue #61 review:
1. **Native FP16 rerank (`l2sq_f16`)**: −50% vector RAM (`1,791 → 896 MB` on DBpedia-1536), faster rerank & graph build, zero recall loss (`0.9995–1.0000` exhaustive).
2. **Hot-path & correctness fixes**: `kStride=17` (prime, fixed phase-locking bug in `select_about` on `m=32` chain blocks), 8-bit radix `kth_key` (non-mutating), `kQueryBlock=64`, direct layout-order `fine_codes_`/`fine_bias_`, `expand()` hop-2 dedup (`kExpandedBit`) + sliding prefetch (`kExpandAhead=12`) + 4-row SIMD scoring.
3. **Bit-plane nested TieredQ (`bitplane=True, residual=True`)**: splits Gaussian-clipped 4-bit PCA-256 codes (`c = 4·c_hi + c_lo`) into 32 B 2-bit MSBs scanned in Pass 1 via register-pinned `U2Weights128` (−47% Pass-1 DRAM traffic: 40 B/vec vs 76 B/vec) + 96 B Pass-2 suffix recovering exact clipped 4-bit PCA-256 (0 extra total storage; beats single-pass 56 B mixed-bit TieredQ `(0,192,64)` whose `V@0.99=70` vs `35–38` and higher ALU µops lost at tight `V`).
4. **All-C++ streaming PCA-first `FastBuild` + `build_graph_from_z`**: streams FP16 directly (`ssyrk_` + `dsyevr_`), projects in 50 MB slabs, runs coarse + fine TieredQ e-means **in PCA space** (6× fewer FLOPs on 1536-d AND tighter Voronoi cells in routing space, cutting scanned vectors `sk` by 36–45%), skips 1536→256 re-projection during graph build, releases build intermediates before returning.

**Full-scale local results (8 thr build, core 0 pinned 1-thr query, Q=500):**
- **DBpedia-1536 (305,696 × 1536):**
  - Baseline (`2c41a20`): build `45.55 s` (incl. f16→f32), peak RSS `5.62 GB`; 1-thr `66.0 / 90.3 / 238.7 µs` (only R=0.9884).
  - FAISS `IVF1024,PQ192x4fs,Refine(Flat)`: build `62.10 s`; 1-thr `103.6 / 164.6 / 406.0 µs`; 8-thr `13.7k / 6.0k / 3.6k q/s`.
  - **HyperHull (FP16 rerank)**: build **`13.58 s`** (`6.50 s` no-graph + `7.08 s` graph; **3.35×** vs baseline, **4.57×** vs FAISS), peak RSS **`2.47 GB`** (−56%); 1-thr **`49.3 / 70.2 / 186.1 µs`** @ R≥0.90/0.95/0.99 (**2.10–2.34×** faster than FAISS).
- **SIFT-1M (1,000,000 × 128, FP16 lossless):** HyperHull `82.0 / 125.5 µs` (23.0k / 12.6k q/s) vs FAISS `PQ64x4fs` `118.1 / 167.7 µs` (10.6k / 9.3k q/s) @ R≥0.90/0.95 (**1.34–1.44×** 1-thr, **1.35–2.18×** 8-thr).
- **GloVe-1.18M (1,183,514 × 100 norm, padded 128):** HyperHull `196.1 / 422.5 µs` vs FAISS `PQ50x4fs` `194.1 / 431.8 µs` @ R≥0.90/0.95 (matches/beats 1-thr even on flat spectrum; 8-thr QPS lower because 40 B padded Pass-1 across 1,200 tiny cells vs FAISS 25 B contiguous lists).

**Process-isolated 100k comparison (`experiments/native/bench_fair.py`, 8 thr, exact subset GT, `VmHWM` peak / post-`malloc_trim(0)` `VmRSS` query RAM):**
- **DBpedia-1536 (100k):** HyperHull dominates ALL 5 metrics at ALL recalls (`5.76 s` build, `878 MB` peak, `403 MB` query RAM; **52.3 / 71.4 / 154.7 µs**, **60.5k / 41.8k / 19.7k q/s** @ R≥0.90/0.95/0.99) vs FAISS `PQ192x4fs` (`8.07 s`, `1269/705 MB`, `96.8 / 159.8 / 388.8 µs`, `15.7k / 12.2k / 5.2k q/s`), FAISS `IVF-RaBitQ1fs` (`8.12 s`, `1290/720 MB`, `155 / 376 / 1164 µs`), FAISS `RR+RaBitQ1fs` (`19.44 s`, `1965/841 MB`, `236 / 497 / 1206 µs`), FAISS `RR+RaBitQ4fs` (`27.48 s`, `1964/931 MB`, `462 / 784 / 1478 µs`), Annoy 100t (`28.35 s`, `1420/822 MB`, `2753 / 6607 / 18521 µs`).
- **SIFT-128 (100k):** HyperHull lowest query RAM (`108 MB` vs `141–232 MB`), **25.0 / 27.5 / 53.0 µs** (**163.7k / 149.5k / 79.4k q/s**) vs FAISS `PQ64x4fs` (`25.0 / 30.2 / 51.3 µs`, `167.2k / 133.9k / 77.3k q/s`), 3.1–4.4× faster than FAISS RaBitQ1fs/4fs, 13–36× faster than Annoy.
- **GloVe-100 (100k):** HyperHull lowest query RAM (`109 MB` vs `130–238 MB`), **73.9 / 127.4 µs** (**58.9k / 32.4k q/s**) @ R≥0.90/0.95 — 4.8–6.0× faster than FAISS RaBitQ1fs/4fs and 17–23× faster than Annoy, slightly behind FAISS `PQ50x4fs` (`61.9 / 93.8 µs`) due to 100→128 zero-padding at small N.

## GH #67 build-time proposals: all negative (2026-11-30, local i7-8550U 8 thr, same-window comparisons)
Laptop thermals move the same build by up to 40% within a session (DBpedia-100k 2.50 → 3.51 s); compare stage timers.
- **Cell-batched BLAS graph** (`graph_cells=True`): pool per fine cell (or per coarse list) chosen by member-mean centroid,
  exact PCA-space sgemm scores (+ γ·o_x·o_y residual term, no effect), exact rerank, reverse edges. Graph recall@16 /
  graph s vs self-search: DBpedia-100k 0.81–0.89 / 1.4–4.8 s vs 0.901 / 0.86 s; GloVe-100k 0.57–0.64 / 1.0–1.8 s vs
  0.749 / 0.82 s; GloVe-1.18M 0.546 / 19.4 s vs 0.770 / 24.3 s. Candidates 32 → 160 (exactly reranked) +0.006 only:
  centroid-chosen pools miss the neighbours of edge rows (worst on flat-spectrum GloVe); per-row routing is essential.
  Cost: fp32 z is 1 KB per candidate vs 40 B 2-bit sketch, and 12–36 rows/cell give too little reuse (profile: sgemm
  packing, memcpy gathers, OpenMP waits). Self-search measured 46 / 33 µs/vec (DBpedia / GloVe 100k, 1 thr), 65 µs at
  GloVe-1.18M (~5k sketched) — not the ~30 → 1–2 µs the issue assumed. Only route left: a multi-query sketch kernel
  scoring sibling rows per code load (router change).
- **Coarse sample/epochs**: 100k: coarse 0.27 → 0.11–0.15 s at 64 rows/list, equal frontier on DBpedia/SIFT/GloVe (but
  ≤5% of build). GloVe-1.18M: coarse 2.6–2.9 s for 256/64/128×1.5 (baseline 2.7/4.0 s): the exact full assignment
  (1.18M × 1024) dominates, not training. Defaults unchanged.
- **graph_k**: 8 loses R≥0.99 on DBpedia-100k, 12 saves no graph time. Keep 16.
- GloVe-1.18M build = 29 s, graph self-search 24 s (84%).
- **Follow-ups (same day)**, `graph_probe.py` / `selfsearch_bench.py` (pinned 1-thr per-row cost + ids hash):
  - Graph params have no slack (GloVe-1.18M graph recall@16 / graph s): 48,96,32,200 0.770 / 22–27 · shortlist 24 0.762 /
    24 · shortlist 16 0.750 / 22 · rerank 24 refine 120 0.761 / 23 · 32,64 0.732 · 24,48 0.698 · 16,32 0.649 / ~14.
  - Recall is routing-coverage bound: exact rerank of *every* routed candidate (rerank = refine = 4000) gives GloVe-100k
    0.7513 vs 0.7491, so exact pair scoring would not allow fewer cells (a pair kernel saves ≤ ~25% scan compute only).
  - Native NN-descent (`graph_method="descent"`, cell-candidate seed, new/old flags, hashed-priority sampling, striped
    locks, PCA space + γ term): DBpedia-100k 0.73–0.82 in 1.2–1.9 s vs self-search 0.90 / 1.0 s; GloVe-100k 0.55–0.63 at
    equal time, 0.78 at 3.7× the time. lance-projector's NN-descent shows the same ceiling (~1.1 s, ~0.77 in PCA space at
    100k before exact full-D passes). The 2-bit sketch router at ~7 ns/candidate is the cheaper k-NN engine here.
  - Self-search profile (1.18M): pass-1 scan 24%, selection (kth_key + select_smallest) ~21%, finish_query 13%, pass-2
    lambdas 8%; static row chunks balanced (max/mean 1.06). 4-way sub-histogram + branchless kth_key: identical ids,
    no measurable gain (57–59 µs/row, noise ±6%) → reverted.
  - Left: sibling-batched multi-query 2-bit kernel (share code loads/unpacking across rows of a fine cell, est. ≤20–30%
    of graph); coarse assignment on coarse_dims (2–4× fewer FLOPs, changes partition, needs frontier + seed check).

## Graph optional? `graph_k=0` vs graph vs FAISS (2026-11-30, local i7-8550U 8 thr, Q=500, two windows)
`bench_fair.py` grid: every build gets 1.5/2/3× wider scans + 1.5/2× reranks; graph builds also get `hops=0` (so their
frontier contains the plain-search one of the same partition), `graph_k=0` builds only `hops=0`.
RAM accounting (fixed same day): all loaders copy the input into anonymous memory (no mmap; `np.ascontiguousarray` of a
float32 memmap returned the map itself), `/proc/self/clear_refs` 5 resets VmHWM after loading. `input_mb` = RSS before
the build (vectors + queries + GT + ~45 MB interpreter/libs), `build_peak_mb` = VmHWM during the build only,
`build_extra_mb` = peak − input, `load_peak_mb` separately. Earlier peak figures in this file mix in loader copies.
| Full scale | Build s (graph stage) | Input / +build / peak MB | Query MB | 1-thr µs R≥.90 / .95 / .99 |
|---|---:|---:|---:|---:|
| DBpedia-305k graph | 10.9–26.4 (5.4–11.3) | 948 / 1,580 / 2,528 | 1,059 | 52–54 / 72–75 / 183–192 |
| DBpedia-305k `graph_k=0` | **6.8** | 948 / 1,582 / 2,530 | 1,042 | 61–62 / 110–114 / 288–290 |
| DBpedia FAISS PQ192x4fs | 54–70 | 1,854 / 1,875 / 3,729 | 1,948 | 103–107 / 155–212 / 416–434 |
| GloVe-1.18M graph | 29–32 (23–27) | 330 / 1,561 / 1,890 | 581 | 192–204 / 405–424 / N/R |
| GloVe-1.18M `graph_k=0` | **5.2–5.5** | 330 / 1,548 / 1,878 | 522 | 276–277 / 573–584 / N/R |
| GloVe FAISS PQ50x4fs | 7.6–7.8 | 503 / 548 / 1,051 | 601 | 186–189 / 333–507 / N/R |
Build s drifts thermally (same config 10.9 vs 19.3 vs 26.4 s); the no-graph build is the graph build minus its graph
stage (non-graph stages 4.5–5.5 s GloVe, 5.5–6.8 s DBpedia). 8-thr QPS also drifted (FAISS GloVe .90: 22k vs 5.6k).
100k triage (no-graph µs vs graph): DBpedia +20–60%, SIFT 2–3× slower, GloVe-100k equal. Cheap graph
(16,32,24,100) is dominated everywhere.
- The graph raises no recall ceiling; it cuts the scan needed for a given recall (GloVe-1.18M R≥0.90: 128/500 lists/cells
  + 1 hop vs 192/800 plain). Its value grows with N (GloVe 0% at 100k → ~40% at 1.18M) and is largest on SIFT.
- No graph: build 5.5–6× faster on GloVe-1.18M, 1.6× on DBpedia; latency +36–44% GloVe, +15–19% (R .90) /
  +46–58% (.95/.99) DBpedia. Graph adds only n·16·4 B query RAM and no build peak.
- **Build RAM is the open problem, not the graph:** HyperHull's build adds ~1.55 GB above its input on both datasets
  (GloVe 5.4× the 289 MB input vs FAISS 548 MB; DBpedia 1.58 GB vs FAISS 1.88 GB on a 2× larger f32 input).
- DBpedia: no-graph beats FAISS on build, input+build RAM, query RAM, latency. GloVe: FAISS wins peak RAM and latency.
- Decision: graph stays default; `graph_k=0` is the documented fast-build mode (high-dim data). Attach-later is the
  route to both.

## Build RAM: where the overhead was and what was cut (2026-11-30, same day)
Peak was the reorder step: input-order `z` + `z_ordered` copy (n·pca_dims·4 B each, 606 MB at GloVe-1.18M) + the
reordered `vectors_f16` (303 MB) = 1.52 GB, matching the measured +1.55 GB. The graph phase then held `z_ordered` plus
~535 MB scratch (rows int64 161, rev 151, dist 80, graph 76, stats 47 MB).
- `permute_rows_in_place` (cycle following, n-byte map) replaces the `z_ordered` copy: bit-identical output (hash of
  graph + search ids), reorder 0.26 s at 1.18M.
- `build_router` frees z before the router ctor when `graph_k=0`, or with `graph_reproject` (default: auto,
  dim ≤ 2·pca_dims), where the self-search re-projects rows per 64-row block. Graph recall@16 identical
  (GloVe-1.18M 0.7698, GloVe-100k 0.749, DBpedia-100k 0.901); graph s equal at 128-d (ABBA 23.5–29.4 s), +55% at
  1536-d (DBpedia stays on z).
- Build overhead above input (`build_extra_mb`): GloVe-1.18M 1,551 → **1,059 MB** (graph and no-graph), DBpedia-305k
  graph 1,580 → 1,417, no-graph 1,582 → 1,351. FAISS: 548 (GloVe), 1,875 (DBpedia).
- **Streaming z** (`stream_z`, default auto: dim ≤ 2·pca_dims and no consumer of z, i.e. `graph_k=0` or
  `graph_reproject`): `Projector` re-projects per stage — coarse sample only, assignment per 8k slab, each coarse list
  inside the fine loop, reordered vectors per slab for the codes; sketch stats from per-cell Σz / per-list Σz² (fp64)
  gathered in the fine loop. ~3.2 projections instead of 1. Not bit-identical (batch-dependent sgemm rounding →
  e-means picks another partition, like a seed change): graph recall@16 0.7490 → 0.7502 (seed 42), 0.7528 → 0.7525
  (seed 43) at GloVe-100k, 0.7698 → 0.7687 at 1.18M; frontier within noise. The non-stream path stays bit-identical.
- GloVe-1.18M build overhead: no graph 1,059 → **562 MB** (FAISS 548; build peak 891 vs FAISS 1,051), build s
  5.64 → 6.44 (ABBA means, +14%); with graph 1,060 → 983 MB, graph stage no measurable change (paired runs both ways).
- Graph scratch (was ~535 MB at 1.18M: rows int64 161, rev 151, dist 80, graph 76, stats 47 MB): self-search writes
  uint32 rows (`kNoRow` = empty) with per-block stats, reverse edges are 4 B candidate positions (distance and source
  row derive from them), and the merge writes each row's edges into its own candidate slot, then compacts to n × k.
  Bit-identical (graph + search hashes on f16/f32, z/re-projected/streaming paths). Graph-build overhead: GloVe-1.18M
  983 → **790 MB**, DBpedia-305k 1,417 → 1,362 MB (z 313 + vectors 939 dominate); graph s unchanged (25.9 s).

## List pruning from first principles (2026-11-30, `experiments/prune/`, 10k real subsets, local)
10k rows of DBpedia-1536 / SIFT-128 / GloVe-100 + 1000 real queries (500 tune / 500 report), flat IVF, R@10.
- **Oracle (exp1):** L=256, R≥0.99 needs 8 lists (3.8–5.2% of vectors) vs centroid+β·r² 62 / 32 / 124 lists
  (25.5 / 13.9 / 54.6%): 3–10× headroom on paper.
- **Facets (exp2–4)** = members grouped by 2nd-nearest centroid. Ranking lists by facet means: −20…−40% at L=256, but
  facets hold ~3 rows there (≈ a member scan); at L=64 (156 rows/list) the gain is gone. Free facet scores from centroid
  distances (exp3) fail: facet offsets ⟂ centroid differences (7–38% variance explained).
- **Per-list scalars (exp6):** est = d² + a_l − 2 b_l·d, fit on pseudo-queries or even real train queries = no better
  than centroid + β·r². List relevance is query-direction specific; no per-list scalar carries it.
- **Fair cost (exp5, routing dots + rows scanned, % of N, best config per target):**
  | | DBpedia R90/95/99 | SIFT | GloVe |
  |---|---|---|---|
  | flat IVF (best L) | 7.0 / 11.1 / 22.6 | 7.4 / 9.6 / 15.7 | 20.1 / 29.7 / 50.4 |
  | 2-level k-means | 5.1 / 9.3 / 27.4* | 5.4 / 7.6 / 13.1 | 19.2 / 28.1 / 50.0 |
  | 2-level cone (spherical k-means of x−c) | 5.3 / 8.8 / 25.6* | 5.1 / 7.0 / 13.4 | 19.3 / 26.0 / 48.6 |
  | facets owned by or facing q's top-T | 5.1 / 8.5 / 21.8 | 6.4 / 8.1 / 13.5 | 21.7 / 32.9 / 57.4 |
  (*grid edge: L≤128, m≤16, T=all.) Every hull summary that costs dots is a finer two-level IVF and gains ≤ 25% over it
  at R90/95, ~0–15% at R99 — nowhere near the oracle. Cone sub-cells ≈ k-means (slightly better on GloVe).
- Conclusion: list/cell-level hull metadata is capped; the R≥0.99 tail is per-member (as the 2026-11-20 rank_gap study
  found). The levers are per-row cost (sketches) and graph expansion, not smarter list pruning.
- **Kernel mean embeddings (exp7, L=256):** list score −log mean_{x∈l} k_σ(q,x) (Gaussian / L2-Laplacian, size
  exponent tuned). Exact (member-scanning) ceiling at R99 %v, σ in units of the median 10-NN distance s0:
  DBpedia gauss σ=0.125/0.25/0.5/≥1: 3.9 / 12.1 / 23.1 / 26–27 (centroid 25.5); SIFT 3.9 / 6.1 / 11.9 / 13.4–13.8 (13.9);
  GloVe 6.4 / 25.3 / 51.2 / 57 (54.6). Laplacian is worse than Gaussian at every σ. The useful regime is σ < s0, where
  the kernel resolves single members. Random features (positive RF for Gaussian, Cauchy RFF for Laplacian) cannot reach
  it: tuning picks σ ≥ s0, and even m = 8–10·D features stay worse than the centroid (SIFT 17.5 vs 13.9, DBpedia
  m=1024 40.6 vs 25.5, GloVe 62.5 vs 54.6). Negative: a summary with signal must resolve members, so it doesn't compress.
- **k-NN graph as list-pruning metadata (exp8, exact 16-NN + reverse edges, optimistic):** scan top F0 lists, then whole
  lists holding ≥ v graph neighbours of the top P rows ("graph-lists") vs scoring those neighbours row by row for 1–2
  hops ("graph-rows", what the router does). Cost (L + rows scored) / N at R90/95/99, L=256:
  DBpedia plain 7.8 / 12.8 / 41.6*, graph-lists 6.5 / 10.0 / 20.0, graph-rows **4.4 / 5.6 / 16.5**;
  SIFT 8.1 / 13.2 / 16.5 · 8.5 / 10.1 / 15.5 · **5.0 / 5.7 / 8.0**; GloVe 25.3 / 32.3 / 102.6* · 22.4 / 32.6 / 58.9 ·
  **14.0 / 26.6 / 47.2**. L=64 is the same picture (DBpedia graph-rows 3.4 / 5.6 / 14.8 vs plain 10.8 / 20.5 / 39.0).
  (*coarse F grid; exp5's best flat L is 22.6 / 50.4 at R99.) Graph-lists ≈ best flat IVF: a graph vote finds the right
  list, but scanning all of it costs 39–156 rows per neighbour found. Graph-rows is 1.5–3× cheaper and beats the
  list-level oracle (SIFT L=64 R99 7.8 vs 10.4%). Best configs sit at the grid edge (P=20, 2 hops).

## HyperHull vs TieredQ IVF-Flat (2026-11-30, `bench_fair.py --methods hyperhull,tieredq_flat,tieredq_sq8`, 100k, local 8 thr)
`tieredq_flat` / `tieredq_sq8` workers run under the repo-root venv (`TIEREDQ_PYTHON`) with `OPENBLAS_NUM_THREADS=1`
(nested BLAS threads oversubscribe: SIFT pinned 391 → 292 µs), library-default 256 lists, nprobe sweep.
1-thr µs @R≥.90 / .95 / .99 (graph = two runs in different windows; noise ±30% this session):
| | HyperHull graph | HyperHull `graph_k=0` | IVF-Flat FP32 | IVF-Flat SQ8 |
|---|---|---|---|---|
| DBpedia | 75–78 / 104–106 / 230–265 | 89 / 132 / 301 | 3,431–4,413 / 3,431 / 10,943 | 2,160 / 5,830 / 33,161 |
| SIFT | 27–43 / 39–48 / 92–116 | 52 / 58 / 145 | 362 / 512 / 1,469 | 646 / 921 / 3,192 |
| GloVe | 122–126 / 137–236 / 337–641 | 150 / 267 / 625 | 1,055 / 1,010 / 1,728 | 959 / 1,703 / N/R (0.982) |
| build s (DBp / SIFT / GloVe) | 12.9–15.4 / 5.0–5.2 / 5.0–6.2 | 10.3 / 1.55 / 2.68 | 5.3 / 0.14 / 2.5 | 1.7 / 2.0 / 0.11 |
| query MB | 403–406 / 112–114 / 121–123 | 399 / 105 / 116 | 663 / 112 / 100 | 230 / 87 / 78 |
IVF-Flat wins build time and (SQ8) RAM; HyperHull, with or without graph, is 3–40× faster at equal recall.
TieredQ IVF-Flat issues seen: single-query search with 8 OpenMP threads ~11.7 ms vs 0.55 ms pinned (per-call
overhead); SQ8 decode makes it slower than FP32 at equal recall.

## Scaling curve 100k / 300k / 1M (2026-11-30, `.cache/run_scaling.sh`, tags `scale*`, local 8 thr)
1-thr µs @R≥.90 / .95 / .99, build s, build peak MB. 1M blocks repeated in reverse order (ABBA): within ±3%.
100k/300k blocks are noisier (FAISS SIFT 300k slower than 1M) — trust 1M and same-block ratios.
| | HH graph | HH `graph_k=0` | FAISS IVF-PQ4fs+Refine | FAISS RR+RaBitQ1 |
|---|---|---|---|---|
| SIFT 100k | 41 / 45 / 124 · 6.6 s · 156 | 45 / 69 / 166 · 1.5 s · 144 | 25 / 30 / 54 · 1.6 s · 181 | 123 / 202 / 296 · 1.8 s · 272 |
| SIFT 300k | 78 / 93 / 173 · 17.2 s · 339 | 37 / 61 / 144 · 2.9 s · 296 | 76 / 132 / 238 · 15.9 s · 386 | 99 / 153 / 295 · 18.2 s · 674 |
| SIFT 1M | 46 / 67 / 230 · 18.6–19.3 s · 943 | 57 / 96 / 306 · 3.9–5.3 s · 747 | 73 / 101 / 175 · 7.9–8.6 s · 1,121 | 184 / 289 / 570 · 11.8 s · 1,965 |
| GloVe 100k | 75 / 127 / 328 · 1.5 s · 155 | 85 / 134 / 325 · 0.4 s · 148 | 61 / 93 / N/R · 0.4 s · 159 | 350 / 620 / N/R |
| GloVe 300k | 105 / 220 / 587 · 7.1 s · 338 | 148 / 300 / 603 · 2.9 s · 295 | 109 / 179 / N/R · 4.7 s · 331 | 504 / N/R |
| GloVe 1M | 175 / 380 / N/R · 23.8 s · 941 | 250 / 521 / N/R · 5.2–5.4 s · 744 | 170 / 303 / N/R · 6.5–6.9 s · 901 | 1,021 / N/R |
- 1M: HH graph beats FAISS PQ on SIFT R90/95 (1.5×), loses SIFT R99 (1.3×: fine_cells 750) and GloVe R95 (1.26×); GloVe
  R90 parity. Max recall GloVe-1M: HH 0.988, FAISS 0.980. No clear ratio trend 100k→1M on GloVe (R95 1.37 / 1.23 / 1.26×).
- Graph = 73–78% of the 1M build (14–19 s). No-graph HH builds faster than FAISS PQ at 1M (3.9–5.4 vs 6.5–8.6 s) with lower
  build peak (744–747 vs 901–1,121 MB) and query RAM (441–453 vs 522–636 MB), but is 1.3–1.8× slower than graph HH.
- GloVe-1M R95: HH scans ~1200 fine cells (~36k 2-bit sketches) vs FAISS nprobe 128 (~150k 4-bit fast-scan codes, 3× the
  bytes) and is still slower: per-code throughput, not code count, is HH's bottleneck at 1M.

## P0 profile + P2 leaf-graph prototype (2026-11-30, 1M, local)
- **Stage profile** (`experiments/native/profile_stages.py`, router QueryStats, pinned 1 thr, bench_fair configs): pass-1
  sketch = 60–70% of query time (GloVe-1M R95 243 of 361 µs, 49.6k rows; SIFT-1M R99 143 of 218 µs, 28k rows), fine
  ranking 15–22%, graph expand only 8–21 µs. ~5 ns per sketched row at 100k (in L3) and at 1M alike.
- `experiments/native/sketch_stage_bench.cpp` reproduces it (227 vs 243 µs): kernel 3.8 ns/row on scattered 1M rows,
  2.2 ns when the 60k rows fit and read ~sequentially; cand list 0.34 + select 0.45 ns/row. THP is already `always`
  (huge pages: no change); prefetch 16 → 64 rows ahead −11%. Pass 1 runs ~10 GB/s from DRAM (40 B/row, single-core
  scattered limit). Levers: fewer bytes/row in pass 1 (e.g. 1-bit + fp16 aux ≈ 20 B), fewer rows, faster kernel only after.
- **Leaf graph** (`experiments/native/leaf_graph.py`): k-means leaves, each row in its `spill` nearest leaves, exact
  faiss.knn per leaf, best-16 forward + reverse edges, installed via `set_graph` into the same router; evaluated at the
  bench_fair `scale` configs (R@10 / µs). SIFT-1M self-search (11–14 s): graph R@16 0.855, 0.906/62 · 0.952/80 · 0.991/248.
  Leaf 1024×3 0.853, 0.906/51 · 0.955/73 · 0.994/241; 4096×3 0.738, 0.905/50 · 0.951/73 · 0.991/238; 8192×3 0.677,
  0.903/51 · 0.953/72 · 0.992/239. GloVe-1M self (18.6 s): 0.753, 0.904/205 · 0.950/401; leaf 1024×3 0.710,
  0.903/189 · 0.951/400; 4096×3 0.632, 0.903/191 · 0.951/397; 4096×2 0.515, 0.901/189 · 0.949/391.
  → Leaf graphs give equal query recall and 2–18% lower µs (neighbours share leaves, probably better locality) even at
  graph R@16 0.5–0.7; graph recall@16 is a poor proxy for query value. Spill 1 loses (SIFT R90 0.871).
  Python timings are overhead-bound (faiss.knn per small leaf 12–30 s, numpy merge 20–27 s, faiss k-means 4096/8192
  27–99 s); compute for 4096–8192 leaves × spill 3 is ~1.1–2.2k pairs/row ≈ 0.3–0.6 TFLOP at 1M → est. 3–6 s in C++
  incl. merge vs 11–19 s self-search. Leaves must come from the builder's own coarse/fine cells (an extra 4096-way
  assignment costs as much as the leaf GEMMs).

## P2 leaf graph in C++ (`graph_method="leaves"`, 2026-11-30, 1M, local 8 thr): negative, opt-in only
`native/cpp/leaf_graph.{hpp,cpp}`: leaves = runs of `graph_leaf_cells` chain-ordered fine cells per coarse list; each row
joins its `graph_spill` nearest leaves by mean (among leaves of the `graph_leaf_probe` nearest coarse lists;
`graph_leaf_reassign=false` keeps its own leaf + spill−1), spill-ins capped at 2× fair share; per (leaf, 256-row block)
sgemm on z with the cell_graph score, bounded-heap top `graph_leaf_k`; then `build_graph_from_candidates` (exact rerank,
now deduplicated, + reverse edges). `HH_LEAF_TIMING=1` prints phases. `experiments/native/graph_query_eval.py` = R@10/µs
at fixed bench configs per build override.
- Scoring is compute-bound: GloVe-1M 4096 leaves ×3 = 2.6k pairs/row ≈ 0.67 TFLOP → 6.8 s (~100 GFLOPS); leaves/spill
  setup < 0.5 s. 8192 leaves (`leaf_cells` 4): 1.4k pairs/row, graph stage 6.2 s vs self-search 19.3 s.
- Graph recall@16 0.50–0.57 vs Python k-means-leaf prototype 0.63 and self-search 0.75; leaf size, spill 4–5, wider
  probe, reassign: all within ±0.004 R@10 at fixed configs.
- **ABBA `bench_fair` 1M** (`.cache/run_leaves.sh`, tags `lg_*`; leaves = probe 16, cells 4, spill 3), 1-thr µs R≥.90/.95/.99:
  | | build s | +build MB | SIFT µs | GloVe µs |
  |---|---:|---:|---|---|
  | self-search | 17.1–18.7 (SIFT) / 24.1–24.2 (GloVe) | 656–676 | 45 / 67–69 / 224–230 | 174–177 / 377–381 |
  | leaves | 11.2 / 11.2 | 1,136–1,153 | 53 / 83–85 / 230–233 | 190–191 / 415–417 |
  Build −35…−54%, but +480 MB build RAM (non-search graph path keeps z_ordered + n×48 candidates) and +17–24% (SIFT
  R90/95) / +9–10% (GloVe) latency. Fails the win criterion (RAM and latency). Default stays self-search.
- The Python prototype's query parity came from global k-means leaves on full vectors; builder-cell leaves are less
  compact and a single reassign step does not fix it. A real fix needs per-list k-means leaves + streaming z (RAM),
  and the scoring cost then rises again → not worth it vs. making self-search cheaper (pass-1 bytes, P1).

## HyperHull vs TieredQ IVF / #55 faiss-tieredq plugin (2026-11-30, local 8 thr, `bench_fair.py` tag `tq`)
Methods `ivftq_<b>` (plugin `IndexIVFTieredQ`, fp16 coarse quantizer; module installed with `uv pip install --target
~/projects/playground/experiments/faiss_tieredq_pkg` against a local **AVX2** Faiss v1.16.0 build
`playground/experiments/faiss-src/install-avx2`, `-C cmake.define.FAISS_TIEREDQ_FAISS_TARGET=faiss_avx2`; the generic
Faiss build ran the fp16 quantizer scalar: build 21.7 → 8.7 s) and `tqivf_<b>` (TieredQ's `TieredQIVFIndex`, repo-root
venv), L2, same nlist as FAISS, codes only (no rerank tier), `OPENBLAS_NUM_THREADS=1`.
Plugin = library speed (SIFT-100k 4 b/dim R≥.90: 1,091 vs 1,105 µs), as #55 reported.
1-thr µs @R≥.90 / .95 / .99 (max recall), query RSS, build s:
| | TieredQIVFIndex | HyperHull (graph) |
|---|---|---|
| SIFT-100k 2 b/dim | N/R (0.820), 72 MB, 3.8 s | 25–41 / 28–45 / 53–124, 108–114 MB, 5 s |
| SIFT-100k 4 b/dim | 1,105 / N/R (0.948), 76 MB, 9.7 s | |
| SIFT-1M 4 b/dim | 10,459 / N/R (0.937), 139 MB, 56 s | 45 / 67–69 / 224–230, ~500 MB, 17–19 s |
| DBpedia-100k 1.5 b/dim | 902 / N/R (0.931), 169 MB, 78 s | 52 / 71 / 155, 403 MB, 5.8 s |
| DBpedia-100k 2 b/dim | 1,076 / N/R (0.939), 182 MB, 78 s | |
| DBpedia-100k 4 b/dim | 8,590 / 18,168 / 85,610 (0.992), 207 MB, 101 s | |
- TieredQ IVF is 17–230× slower at equal recall and caps at R@10 0.93–0.95 below 4 b/dim; above 2 b/dim it leaves the
  nibble kernels (`max_scan_bits` cap) and gets ~8× slower per row. Fixed cost ~190 µs/query (SIFT-100k nprobe 1).
- It wins query RAM 1.5–3.6× (codes only; HyperHull's RAM is the FP16 rerank store: 3 KB/row on DBpedia, 256 B on SIFT).
- HyperHull without the FP16 store in RAM keeps ~200 B/row (40 B pass 1 + 96 B suffix + 64 B graph): below TieredQ
  1.5 b/dim on DBpedia (288 B), above it on SIFT (24–64 B). → combine: HyperHull routing + codes in RAM, exact rerank
  of the top V (30–60) from SSD (TieredQ nested tier / `TieredQFileRows`).

## HyperHull + TieredQ codecs (#55 option A prototype, 2026-11-30, DBpedia-100k, local, 1 core, uncommitted)
Router final stage is selectable: FP16 exact (default), `attach_sq8(rows)` (per-dim min/max uint8) or
`attach_tieredq(rows, code_bits, refine_bits=, max_scan_bits=, stage1=)` (TieredQ prefix, optional
`TieredQRefinement` suffix rescoring the best `search(..., tq_refine=)`). `stage1=True` packs the prefix in sketch
record order and scans the selected fine cells in place (`TieredQFastBlocks::Scanner::score_range`), skipping the
sketches and graph: the lowest-RAM layout (nested-IVF style). Scripts: playground/experiments/hh_bench/
`final_modes.py` (fp16/sq8/tq), `tq_refine.py`, `tq_stage1.py` (`FPC=` fine_per_coarse override).

| config (0.99 route) | B/row codes | R@10 route x1 / x2.5 | us at x2.5 |
|---|---:|---|---:|
| FP16 final | 3,072 | 0.990 / 0.997 | 250 |
| SQ8 final | 1,536 | 0.985 / 0.992 | 246 |
| PCA sketch stage 1 + TQ 2 + refine 4 | 1,160 | 0.985 / 0.992 | ~540 |
| PCA sketch stage 1 + TQ 2 uncapped, no refine | 390 | 0.961 (x1.5) / 0.964 | ~500 |
| TQ stage 1 (prefix 2, nibble) + refine 2 | 784 (+8 id, no sketch/graph) | 0.977 / 0.985 | ~1,900 |

- Recall ceiling of a TQ final tier = stage-1 coverage, not TQ bits (refine +4 vs +6: both 0.985 at x1).
- TQ stage 1 costs ~50 ns per kernel-processed doc at 1536-d / 2 b/dim (384 B read); small fine cells
  (~12 rows) overscan 2.5x in 64-doc chunks; fine_per_coarse=8 cuts overscan to 1.4x but loses ~0.02 recall at x1.
  PCA pass-1 (40 B/row) is ~10x cheaper per row: a TQ stage 1 needs a thin prefix (0.5-1 b/dim).
- Fixed TQ costs per query at 1536-d: query GEMM 70-90 us (hardware floor); refinement prefix decode
  (`TieredQFastBlocks::rows`) ~6.5 us/row, scalar-bound: needs a SIMD decoder.
- Library additions (TieredQ, new paths; existing indexes unchanged, verified bit-exact where claimed):
  `query_weights_gemm`, `TieredQRefinement::query_gemm`, AVX2 refinement kernel, AVX2 nibble table builder
  (bit-identical to scalar), `TieredQFastBlocks` slot rows (`encode_slot_rows`/`write_slot_row`) and `score_range`.
- Timing hygiene: Rust builds / VS Code startup doubled latencies; wait for load < 1.5 before timing.

### Revised verdict (2026-12-01, same window, `local_all.sh dbpedia`, log hh_bench/local_dbpedia.log)
The first verdict below missed stage-1 TQ at prefix 0.5 (nested's best). Same window, ~585 B/row per row:
stage-1 TQ 0.5 + 2.5: 0.969/396, 0.974/467, 0.978/617, 0.982/728 us; nested 0.5 + 2.5 (GEMM patch): 0.972/497,
0.975/553, 0.979/681, 0.982/1,003 -> HyperHull routing 5-25% faster at equal per-row bytes, but the prototype still
holds FP16 rows + sketches + graph (peak RSS 2,166 vs nested 1,401 MB). SQ8 class: HyperHull + SQ8 final 0.985/118,
0.989/182, 0.992/242 us vs nested + SQ8 exact (finals 20) 0.986/689, 0.989/835 vs FAISS IVF-PQ192x4fs+Refine
0.955/116, 0.991/276 (query RSS 716 MB). Takeaways: the GEMM query paths (~3x for nested) are the main win;
HyperHull pays off in the SQ8 class, only marginally in the low-RAM class. Low-dim and 1M phases not run yet.

### First verdict: nested IVF matches TQ stage 1 prefix 1 (2026-11-30, experiment 1 of 4; superseded above)
Same window (A B A', load < 1.5), DBpedia-100k, 1 core, 3 b/dim total in every config. `TieredQNestedIVFIndex`
(256 lists, no router, suffix tier in RAM) built from a playground copy of the library whose nested search uses
`query_weights_gemm` + `TieredQRefinement::query_gemm` (2-line patch of `src/tieredq_nested.cpp`, not applied
here). Without it nested pays ~1.5 ms/query of refinement query projection. Scripts: playground/experiments/hh_bench/
`nested_ivf.py`, `exp1.sh`, logs `exp1.log`, `exp1_edge.log`.

| config | per-row B (codes+ids) | R@10 / us |
|---|---:|---|
| stage-1 TQ prefix 1 + refine 2, route x1 / x2.5 (tq_refine 20-40) | 577 + 8 + cells | 0.970/490, 0.972/574, 0.979/872, 0.981/960 |
| nested prefix 0.5 + 2.5, c40 | 96 + 480 + 8 | 0.962/461, 0.972/541, 0.975/612 |
| nested prefix 0.5 + 2.5, c80 | same | 0.970/568, 0.979/734, 0.981/763*, 0.982/895* |
| nested prefix 1 + 2, c40 | 192 + 384 + 8 | 0.972/745 (np48), 0.980/1,131* |
| nested prefix 2 + 1, c20 | 384 + 192 + 8 | 0.968/1,364 (np48) |

\* extension pass (nprobe 40-128) started at load 2.5, so those points are if anything pessimistic for nested.
- Both hold the same fixed ~100 MB refinement model + codec (~1 KB/row at 100k: nested `storage_bytes` 1,114-1,510
  B/row incl. it); per-row bytes are equal, so the comparison is latency at equal RAM.
- Stage-1 TQ is ~10% faster at R 0.970; nested prefix 0.5 is 16-20% faster at R >= 0.979 and keeps rising
  (0.982 at nprobe 128). Build: nested 62 s (codec/refinement training + encode) vs stage-1 attach 59 s plus the
  HyperHull router build. Thin prefix (0.5 b/dim) + wide suffix is the nested sweet spot; prefix 2 loses everywhere.
- Decision: stop the HyperHull + TQ stage-1 direction (experiments 2-4 not run); improve the nested index instead
  (GEMM query paths are the first, ~3x latency win at 100k).
- Harness pitfall: the system OpenBLAS is the OpenMP build: it ignores `OPENBLAS_NUM_THREADS` and spins forever in
  `exec_blas` after `omp_set_num_threads(1)`; call `openblas_set_num_threads(1)` (ctypes) before pinning.

## Library port: `tq::IVFHyperHullIndex` (2026-12-01, `include/tieredq/ivf_hyperhull.h`, Python `tieredq.IVFHyperHullIndex`)

The production path now lives in the TieredQ library; this prototype stays the place for experiments.

What the port contains:
- FastBuild (fp32 input only, non-streaming z).
- Bit-plane residual sketches.
- An optional self-search graph with reverse edges.
- An SQ8 or FP16 final stage.
- The sampled-threshold + radix select, and runtime AVX2/FMA/F16C kernels with a scalar fallback.
- Query projection as an sgemm instead of fp16 strips.

What it drops:
- Legacy and TieredQ sketch modes.
- Leaf, cell and NN-descent graphs.
- Stage-1 TQ.
- `beta`.

Files:
- `src/ivf_hyperhull_build.cpp`, `src/ivf_hyperhull_engine.{h,cpp}`, `src/ivf_hyperhull_index.cpp`.
- Headers `src/ivf_hyperhull_{state,kernels,select}.h`.
- Test `tests/test_ivf_hyperhull.cpp`.

Parity on DBpedia-100k (256 lists, FP16 final, 1 core, same widths):
- Recall@10 is identical at the 0.95 / 0.99 targets: 0.9522 / 0.9896.
- Instructions per query are within 2% (`perf stat -e instructions:u` over the search loop only): 415 k vs 407 k and
  954 k vs 936 k (playground `hh_bench/perf_ops.sh`).
- The first port spent 1.75-2x the prototype's time: `nth_element` selection, then a per-row horizontal sum and an
  unfused sketch scoring loop.
- Cycles still read 8-14% higher at equal instructions, but they were measured during a host build. Compare wall time
  again on a quiet host.
- Library build RSS is higher only because its input is fp32 (the prototype took fp16).

`effort` 1 equals the tuned 0.95 target (32 / 80 / 20 / 140, 1 hop 16 / 8).

Not ported yet:
- fp16 input.
(`stream_z` and graph reprojection: ported as `projections`, see "Library build RAM" below.)

### Library defaults vs FAISS at an equal final store (2026-12-01, DBpedia-100k, 256 lists, 1 pinned core, quiet host)

Setup:
- Script `hh_bench/fair_faiss.py`, log `hh_bench/fair_faiss.log`; run order A-B-A'.
- HyperHull is at its defaults (SQ8 final, graph_k 16).
- FAISS is `IVF256,PQ192x4fs,Refine(SQ8)`, best of an nprobe 4-64 × k_factor 2-16 grid.

Results (HyperHull values are the mean of A and A'):

| recall@10 | HyperHull | FAISS PQ+Refine(SQ8) | speedup |
|---|---|---|---|
| 0.95 | 0.9494 @ 61 us | 0.9520 @ 113 us | 1.8x |
| 0.97 | 0.9688 @ 85 us | 0.9662 @ 157 us | 1.8x |
| 0.98 | 0.9788 @ 106 us | 0.9768 @ 175 us | 1.7x |
| 0.987 | 0.9868 @ 162 us | 0.9812 @ 214 us (grid edge) | |

Cost per index:

| | B/row | build | build peak RSS |
|---|---|---|---|
| HyperHull | 1,780 | 2.5 s | 1,570 MB |
| FAISS PQ+Refine(SQ8) | 1,661 | 3.7 s | 1,182 MB |

- Refine(Flat) at 6,268 B/row gives no recall over Refine(SQ8) at this range.
- IVF-SQ8 without refine is 6-30x slower (0.946 at 1.4 ms).

Open issues:
- ~~HyperHull's effort curve flattens near 0.987~~: fixed by the effort retune below. Fine-cell coverage was the
  limit, not rerank.
- Build RSS is +390 MB from holding z plus the graph build buffers; port `stream_z`.

### Library build RAM: projections modes + graph scratch (2026-12-01, DBpedia/SIFT-100k, local 8 thr, uncommitted)

Scripts in playground `hh_bench/`: `build_ram.py` (overhead = VmHWM after `clear_refs` minus RSS before the build),
`serialize_hash.py` (bit-identity), `recall_stream.py` (recall@10 at effort 1/2/4 across seeds),
`stream_timing.sh` (A-B-A', waits for load < 1.5), logs `stream_timing.log` / `stream_timing2.log`.

- **The brief's fine-stage RSS jump (764-867 MB at 8 thr) did not reproduce.** Committed build 5997696: 320 MB no
  graph / 345 MB graph over 6 runs; 1 thread 294 MB; one malloc arena -5 MB; `glibc.malloc.hugetlb=1` no change.
  Thread arenas cost ~5-25 MB here. No `malloc_trim` added.
- **Streaming** (now `projections = stream`; not serialized). Without z: coarse sample projected once and held (re-projecting it per
  e-means batch cost +0.4-1 s at 1536-d), assignment per slab (~16 MB centred rows) filling outside2, each list
  re-projected inside the fine loop (512-row slabs per thread) with per-cell sum(z) / per-list sum(z^2) in fp64,
  sketch grid from those sums, records re-projected in record order for the codes, graph self-search routes gathered
  input rows (`QueryEngine::route`). Files: `src/ivf_hyperhull_projector.h`, encoding split into
  `src/ivf_hyperhull_encode.cpp` + `src/ivf_hyperhull_build.h`.
- **Graph merge:** reverse edges are 4 B positions (8 B only if rows x (k+1) >= 2^32), each record's edges are merged
  into its own candidate slots, then compacted to n x k in place.
- **Non-stream path bit-identical** (serialize sha256 of graph+SQ8 / no graph / graph+FP16 at DBpedia-100k, 8 thr).
  Builds are deterministic per thread count only (3 threads give other hashes, before and after).
- Recall@10 effort 1/2/4, means over seeds 42/1/2, held -> stream: DBpedia 0.9523/0.9702/0.9837 -> 0.9516/0.9717/0.9837;
  SIFT 0.9665/0.9795/0.9875 -> 0.9679/0.9800/0.9879 (seed spread ~0.005 at effort 1).

| 100k, overhead MB / build s (graph, no graph) | fp32 (held z) | stream | FAISS PQ+Refine(SQ8) |
|---|---|---|---|
| DBpedia-1536 | 337-341 / 311-318, 2.6-2.7 / 1.8-1.9 s | 262-268 / 248-258, 3.9 / 2.7-3.0 s | 540-553, 3.7-4.7 s |
| SIFT-128 | 130 / 103-105, 0.9 / 0.3-0.4 s | 85 / 66, 1.0 / 0.3-0.5 s | 96-97, 0.6 s |

- Streaming is free at 128-d and costs ~+1 s (+50-60%) at 1536-d for -20% RAM (every row is re-projected 3 more
  times).
- **`stream_build` became `IVFHyperHullConfig::projections`** (`IVFHyperHullProjections` fp32 / fp16 / stream; Python
  `projections=None|"fp32"|"fp16"|"stream"`). fp16 holds z as float16 (`HeldProjections` in
  `src/ivf_hyperhull_projector.h`, F16C decode per stage) and derives the sketch grid from per-cell sums like stream.
  **Default (unset): stream at dimensions <= 2 x pca_dims, else fp16.** fp32 stays bit-identical to 5997696.
- Quiet A-B (`hh_bench/projections_timing.sh`, log `projections_timing.log`), overhead graph / no graph, build s:
  1536-d fp32 340-342 / 315-317 MB, 2.4-2.7 / 1.6-2.1 s; fp16 293-297 / 284-285 MB, 2.7-2.8 / 1.8-1.9 s (free).
  512-d (DBpedia truncated, the auto boundary): fp16 192 / 179-180 MB, 1.6 / 0.8-0.9 s; stream 151-155 / 146-147 MB,
  1.8 / 1.0 s (+0.1-0.2 s for -35 MB), so the boundary stays at 2 x pca_dims.
- Recall@10 DBpedia-20k subset, effort 1/2/4, means over seeds 42/1/2: fp32 0.9557/0.9773/0.9894, fp16
  0.9549/0.9783/0.9895, stream 0.9557/0.9771/0.9891 (`hh_bench/recall_stream.py`).
- Stream peak at 1536-d is now set by PCA (sample 32,768 x 1536 x 4 B = 201 MB; stage peak 242 MB) and encode
  (SQ8 store 150 MB + sketches). Next lever there: accumulate the PCA scatter slab by slab (stream path only), or
  hold z as fp16 (half of z, no re-projection).

### Effort retune (2026-12-01, DBpedia/SIFT-100k, 1 pinned core, uncommitted)

Scripts in playground `hh_bench/`: `effort_grid.py` (rerank x refine), `effort_expand.py` (ceiling, hops,
expand widths, fine_cells), `effort_fine.py` (timed shortlist x fine_cells grid), `effort_ab.py` (old vs new A-B-A').

- **Rerank / refine were not the limit.** At effort 4-8, rerank past 60 adds <= 0.0025 (DBpedia) and nothing on
  SIFT past 30; refine x1.5-2 adds nothing. hops 2 / expand_exact 16-32: <= +0.003, only at effort <= 3.
- **Fine-cell coverage is.** fine_cells x2 at the same shortlist adds +0.0025-0.005. SQ8 ceiling (all cells,
  exhaustive rerank): DBpedia 0.9938, SIFT 0.9920. The old curve stopped at 0.990 because shortlist hit the list
  cap at effort 8 and fine_cells = 2.5 x shortlist stopped with it.
- **New `search_params`**: effort <= 2 unchanged; above it shortlist 2 sqrt(L) sqrt(2e), fine_cells 5 sqrt(L) e
  (capped at the shortlisted cells), refine / rerank unchanged.

| effort | DBpedia old | DBpedia new | SIFT old | SIFT new |
|---|---|---|---|---|
| 4 | 0.9848 / 127 us | 0.9840 / 126 us | 0.9866 / 98 us | 0.9866 / 93 us |
| 8 | 0.9898 / 209 us | 0.9894 / 194 us | 0.9902 / 170 us | 0.9902 / 151 us |
| 12 | 0.9898 / 221 us | 0.9908 / 265 us | 0.9902 / 182 us | 0.9912 / 209 us |
| 16 | 0.9900 / 255 us | 0.9914 / 342 us | 0.9902 / 191 us | 0.9916 / 268 us |

### Library at 1M vs FAISS (2026-12-01, local i7-8550U, effort retune in, uncommitted)

Setup:
- Scripts in playground `hh_bench/`: `fair_1m.py` (1 pinned core us, then 8-thread QPS on 4,000 queries),
  `summarize_1m.py`, `build_ram.py`. Logs `fair_1m.log`, `build_ram_1m.log`.
- 1,024 lists. HyperHull at its defaults (SQ8 final), graph_k 16 and 0, effort 0.5-16.
- FAISS is `IVF1024,PQ{64|50}x4fs,Refine(SQ8)`, nprobe 8-256 x k_factor 2-16.
- **The SIFT/GloVe timings below were taken while a Rust build ran on the host; SIFT was re-timed quietly
  (`fair_1m_quiet.log`): HH 0.9498 @ 101 us vs FAISS 0.9518 @ 109 us, 0.97 159 vs 161 us, 0.98 249-334 vs 195 us.
  So SIFT-1M is a tie up to 0.97, and HH loses 1.3-1.7x only at >= 0.98.** Instruction counts agree (below).

SIFT-1M, best time / QPS reaching each recall@10:

| | 0.90 | 0.95 | 0.97 | 0.98 | 0.985 |
|---|---|---|---|---|---|
| HH graph, 1 core | 85 us | 147 | 183 | 428 | 559 |
| HH no graph, 1 core | 106 | 174 | 309 | 462 | 770 |
| FAISS, 1 core | 81 | 115 | 170 | 208 | 275 |
| HH graph, 8 thr QPS | 47.3k | 18.4k | 15.5k | 5.6k | 4.2k |
| FAISS, 8 thr QPS | 39.3k | 26.5k | 17.6k | 15.2k | 10.4k |

- The HH curve tops out at 0.989 (effort 16, 1.06 ms); FAISS at 0.9856 within its grid.

GloVe-1.18M (angular), 1 core:

| recall@10 | HH graph | HH no graph | FAISS |
|---|---|---|---|
| ~0.91 | 0.9096 / 356 us | 0.8968 / 272 us | 0.9070 / 289 us |
| ~0.93 | 0.9292 / 426 us | 0.9196 / 391 us | 0.9306 / 393 us |
| ~0.94 | 0.9416 / 531 us | 0.9348 / 510 us | 0.9374 / 491 us |
| 0.956 / 0.964 | 733 / 971 us | | not reached (grid max 0.9374) |

Cost per index:

| | build (8 thr) | build overhead | index | B/row |
|---|---|---|---|---|
| SIFT HH graph / no graph | 25-27 / 7.6-8.2 s | 550 / 301 MB | 270 / 209 MB | 283 / 219 |
| SIFT FAISS | 8.3-10.5 s | 569 MB | 161 MB | 169 |
| GloVe HH graph / no graph | 36 / 6.1-7.1 s | 606 / 303 MB | 287 / 215 MB | 254 / 190 |
| GloVe FAISS | 7.6-13 s | 531 MB | 151 MB | 134 |

Verdict (low-dimensional 1M sets; SIFT corrected by the quiet re-run above): tie up to 0.97, loss above.
- **Where we lose:**
  - SIFT search is 1.3-1.7x slower at 0.98-0.985 (1 core, quiet); 8-thread QPS is 1.4-3x lower from 0.97 up.
  - GloVe is 1.2x slower at 0.91 and about equal at 0.93-0.94.
  - Index B/row is 1.7-1.9x FAISS's, from the sketch and the graph; the SQ8 rows are the same size.
  - The graph build takes 70% (SIFT) / 83% (GloVe) of build time, so graph builds are 2.6-4.8x slower than FAISS.
- **Where we win:**
  - GloVe recall past 0.94: HH reaches 0.956-0.964, beyond FAISS's grid (FAISS needs k_factor > 16 there).
  - Without the graph, build RAM is about half of FAISS's at equal or faster build time.
- At 1536-d the projection cost is amortized and HH wins (1.7-1.8x, see above). At 100-128-d the sketch + graph
  overhead per row is about the same size as the vector, and FAISS fast-scan PQ is cheaper. Baseline for #68.

### landmark-nomic-768 (VIBE, 760,757 x 768 normalized, 2026-12-01, local, uncommitted)

Data: `huggingface.co/datasets/vector-index-bench/vibe` `landmark-nomic-768-normalized.hdf5`, converted to
`~/data/ann/vibe/landmark_{base,q,gt}.npy` (test queries 500-999, file GT = exact L2 on the normalized rows).
Loader: playground `hh_bench/bench_data.py`. Logs `fair_landmark.log`, `fair_landmark_kf.log` (FAISS k_factor 16-128).
PCA energy in the top 64 / 256 dims: 0.69 / 0.92 (DBpedia-1536 0.49 / 0.81, GloVe 0.72 at 64 of 100, SIFT 0.94 at
64 of 128: SIFT decays fast, GloVe is the flat one).

| recall@10 (1 core) | HH graph | HH no graph | FAISS IVF1024,PQ96x4fs,Refine(SQ8) |
|---|---|---|---|
| 0.975 | 0.9758 @ 71 us | ~86 us | 0.9750 @ 253 us (nprobe 16 kf 64) |
| 0.986 | 0.9860 @ 96 us | 110 us | 0.9858 @ 292 us (32 / 64) |
| 0.990 | 0.9902 @ 117 us | 171 us | 0.9910 @ 699 us (128 / 128) |
| ceiling | 0.9930 (effort 6) | 0.9930 | 0.9910 in grid |

- 8 threads: HH 67k / 37k / 21k QPS at 0.976 / 0.986 / 0.992; FAISS 25k at 0.95, kf 16 tops out at 0.965.
- Build: HH 27-28 s (graph) / 11 s (no graph) vs FAISS 35-38 s. Overhead above the 2.2 GB input: 3.56 / 3.38 vs
  4.06 GB. Index 719 / 673 vs 602 MB (991 / 927 vs 829 B/row).
- Why HH wins here: PQ96x4 is 8 dims per 4-bit subquantizer, too coarse at 768-d, so FAISS needs k_factor 64-128
  (640-1,280 SQ8 distances at 768-d per query). HH's PCA-256 sketch holds 92% of the energy, so it reranks 20-60.

### Why FAISS fast-scan is fast (SIFT-1M, perf on the search loop, 1 core, quiet host)

Scripts: playground `hh_bench/profile_1m.sh <stat|record> <ds> <rows> hh <effort> | faiss <nprobe> <kf>`
(`EVENTS=` overrides the counters), logs `profile_sift.log`, `profile_sift_mem.log`.

| per query | HH effort 1 (0.9498) | FAISS 32/8 (0.9518) | HH effort 4 (0.9798) | FAISS 64/16 (0.9824) |
|---|---|---|---|---|
| instructions | 475 k | 954 k | 1,422 k | 1,729 k |
| cycles | 304 k (IPC 1.6) | 388 k (IPC 2.5) | 874 k (IPC 1.6) | 679 k (IPC 2.5) |
| L3-miss stall cycles | 45 k | 33 k | | |
| branch misses | 2 k | 2 k | 5 k | 3 k |
| rows scanned (est.) | ~4.9 k (160 cells x ~30) | ~31 k (32 lists x ~977) | ~10 k | ~62 k |

- FAISS spends ~12 cycles per scanned row, everything included. The fast-scan kernel:
  - Each subquantizer's 16-entry uint8 LUT lives in a register, and `vpshufb` looks up 32 rows per instruction.
  - Codes are interleaved in 32-row blocks, so sums accumulate vertically in uint16 with no horizontal adds.
  - ~1,000-row lists are contiguous streams the hardware prefetcher follows.
  - The coarse step (`fvec_L2sqr`, 1,024 x 128) is 10-15% of time.
- HH scans 6x fewer rows but spends ~60 cycles per row.
  - `plane_scores` takes 31-45% of cycles, and 20% of its samples sit on the `prefetcht0` after the row load.
  - It reads ~30-row (~1 KB) cells scattered across memory, so every cell starts a fresh DRAM stream.
  - Its per-row horizontal layout costs `maddubs` + `madd` + `phaddd` per row.
  - Selection (`kth_key`, `select_smallest`) is another 15-19%.
- So the LUT is half of the answer; the other half is layout (32-row vertical blocks, long contiguous lists).

Ideas, cheapest first:
- Prefetch the next selected cell while scanning the current one.
- Larger fine cells at 1M (`fine_per_coarse` 8-16).
- A fast-scan layout for the MSB plane: 2 bits x 2 dims = one nibble, so 64 nibble LUTs over 32-row blocks.

### Fast-scan transfer attempts (2026-12-01, SIFT 10K/100K/1M + landmark, 1 pinned core): all negative, reverted

Harness: playground `hh_bench/speed.py <ds> <rows> [efforts]` (caches the serialized index in ~/data/ann/hh_cache;
`REBUILD=1` after format changes), `reinstall.sh`, `profile_1m.sh` (now `{cycles,instructions}` grouped per symbol).

- **The 1M scan is not memory bound.** THP is on, TLB walks are ~5k cycles per query, and L3-miss stalls are
  ~10% of 316k cycles (effort 1).
- **Cross-cell prefetch** (2 selected cells ahead): one run read -5..-12% at 1M, but a quiet repeat on the same
  cached index was equal to baseline (52 / 83 / 137 / 235 vs 54 / 83 / 138 / 233 us), and cycles were 316k vs 304k.
  Noise; reverted.
- **fine_per_coarse 16** (2x larger cells): worse at 1M on SIFT and landmark (0.974 @ 224 us vs 0.970 @ 128 us),
  even at 100K. Finer cells route better than they cost.
- **FAISS-style transposed sketch MSB plane** (32-record blocks, 64 uint8 nibble LUTs via vpshufb, uint16 even/odd
  accumulation; format v2):
  - Recall was identical at 10K to 1M, so the uint8 LUT is precise enough.
  - The kernel ran ~13 instructions per computed row, vs ~30 for the row kernel.
  - Net it was slower: 758k vs 496k instructions per query at 1M effort 1; 115 vs 78 us at 1M, 50 vs 36 us at 100K.
  - Cause: cells are ~30 rows at 1M (~12 at 100K, ~3 at 10K) and start mid-block. Each spans ~2 blocks, so the
    kernel computes ~14k rows for ~4.9k needed.
  - The refine and expansion rows must also be gathered from the transposed blocks (9% of instructions).
  - Zero waste would cap the gain at ~15% at 1M. Padding cells to blocks costs +16 B/row at 1M, +50 B/row at 100K.
- **Lesson:** fast-scan pays because IVF lists are ~1,000 contiguous rows. HyperHull's speed comes from scanning 6x
  fewer rows in tiny fine cells, and that granularity is exactly what blocked SIMD layouts can't use. The remaining
  per-query cost is spread out: sketch kernel 30%, selection ~20%, fine-cell ranking ~16%, refine/expand ~15%.
  No single kernel change gives more than ~10-15%.

### Conceptual leaps probed (2026-12-01, local, loaded host: recall and op counts trustworthy, µs only within a run)
Scripts / logs: playground/experiments/hh_bench/{oracle_stop,cascade_stop,graph_walk,graph_proto}.py + .log.
- **#1 adaptive per-query effort / early stopping: not worth it.**
  - Oracle (each query at its smallest sufficient effort) would be 1.8-6x at equal recall; 56-87% of queries are
    done at effort 0.5.
  - Realistic rule (stop when top-10 at effort e equals top-10 at e/2) recovers only 1.0-1.16x on SIFT-1M,
    1.1-1.27x landmark, 1.2-1.45x GloVe, and only with an incremental engine. Restarting per rung is 0.55-0.8x.
    Stable-looking queries still miss neighbours.
- **#2 graph best-first search (#68): strong positive.**
  - The current multi-hop expand (hops / expand_from / expand_exact) saturates after 2 hops: ~+0.005 recall.
  - Python prototype: HNSW-style best-first (ef) from HH effort-0.5 top-10 seeds, exact fp32 distances, counting
    distance evals per query:

    | set | graph | 0.98 | 0.99 | top |
    |---|---|---|---|---|
    | SIFT-100K | exact 16-NN + reverse (HH graph, best case) | ~570 | n/a | 0.986 @ 982 |
    | SIFT-100K | RNG-pruned, exact 64-NN candidates, mean deg 14 | ~300 | 487 | 0.999 @ 1,527 |
    | SIFT-100K | RNG-pruned, HH self-search candidates, mean deg 9.6 | ~350 | 637 | 0.998 @ 1,136 |
    | SIFT-1M | RNG-pruned, HH self-search candidates, mean deg 11.2 | ~857 (0.982) | ~1,400 | 0.993 @ 1,578 |

  - Fixed HH at 1M: 0.986 @ effort 8 (444 µs), 0.989 @ effort 16 (810 µs). FAISS: 0.98 @ ~195 µs.
  - Measured cost per eval (quiet host, hh_bench/eval_cost/eval_cost.cpp): random 128 B SQ8 rows at 1M cost 45 ns
    with each neighbour batch (8-16) prefetched, 80-88 ns without.
  - With ~55 ns per eval including heap and visited set: 0.98 ≈ 57 + 47 ≈ 105 µs, 0.993 ≈ 57 + 87 ≈ 145 µs. That is
    ~1.9x FAISS at 0.98 and ~5.6x fixed HH at 0.989. Still an estimate until implemented; SQ8 instead of fp32
    costs some recall.
  - Quiet re-time of #1 on SIFT-1M: same verdict, 1.02-1.19x incremental, 0.57-0.66x restart.
  - Fix needed:
    - Prune the graph by RNG / HNSW from the existing self-search candidates.
    - Store a variable degree (mean 10-14, below today's 16).
    - Replace the fixed-hop expand with an ef-bounded best-first walk on SQ8, prefetching neighbour batches.

### GH #68: CSR RNG graph, best-first `LinearPool` walk, centered `dot_u8_i16`, and high-dim `nav_q4` (2026-12-01, uncommitted)

Implemented in `src/ivf_hyperhull_{kernels.h,state.h,encode.cpp,build.cpp,engine.{h,cpp},graph.cpp,index.cpp}`,
`include/tieredq/ivf_hyperhull.h`, `bindings/ivf_hyperhull.cpp`, and `tests/test_ivf_hyperhull.cpp`:

- **Centered `dot_u8_i16_avx2` SQ8 kernel (`sq8_norm2`, 4 B/row):** centers SQ8 codes around 128 (`v = step * (code - 128)`)
  to prevent catastrophic cancellation on signed/normalized vectors (GloVe, Landmark, DBpedia), using `vpmovzxbw` +
  `vpmaddwd` (~24 instructions / ~10 cycles for 128-d vs ~112 instructions for `l2_sq8_avx2`). Final top-k results are
  exact-rescored with `l2_sq8`.
- **High-dim 4-bit PCA navigation store (`nav_q4`, when `dimensions > pca_dims` and `graph_k > 0`):** contiguous 128 B
  4-bit nibble-packed PCA-256 codes (`pca_dims / 2` bytes = 2 cache lines) + 8 B `[|z_hat|^2 + outside2, sqrt(outside2)]`.
  Both graph build and best-first walk run on 128 B `nav_q4` (~14 cycles/eval via `nibble_lanes`), reranking only the top
  `rerank` beam results on full-dim SQ8/FP16.
- **Trimmed graph-mode storage:** when `graph_k > 0`, `sketch_suffix`, `sketch_full_terms`, and `record_cell` are never
  allocated/serialized (saves 44 B/row on SIFT/GloVe, 108 B/row on Landmark/DBpedia); `graph_k=0` keeps full sketches.
  Serialization bumped to `format_version = 2` (v1 files remain readable).
- **CSR RNG graph (`src/ivf_hyperhull_graph.cpp`, default `graph_k = 24`):**
  - Tried and rejected: (a) 1-pass ParlayANN batch-incremental Vamana (needed 2.4× wider `ef` at 1M and slower build on
    GloVe due to hubness/flat-spectrum expansion), (b) 2-stage IVF-seed + multi-hop graph polish (+9–18 s build for ≤0.002
    recall gain).
  - Winner: compact MSB-only self-search (`32/64/48/0` at 1024 lists, scoring on compact `sq8`/`nav_q4`) with immediate
    forward RNG pruning (`alpha = 1.0`, avoiding any N × C candidate matrix) + deterministic reverse-edge RNG merge with
    fast-path copy when `deg <= max_deg`. Bit-for-bit deterministic independent of thread count.
- **Best-first `LinearPool` walk (`IVFHyperHullSearch::ef`):** flat sorted beam in L1 cache with checked-bit cursor,
  word-deduplicated `touched_words_` bitset reset, and back-to-back neighbor batch prefetching. `search_params(effort)`
  uses a scale-invariant MSB seed (`~1.5 * sqrt(rows) * effort^0.25` rows) + `ef = 32 * effort` + dimension-aware
  `rerank`.

Full-scale results vs FAISS `IVF1024,PQ{dims/8}x4fs,Refine(SQ8)` (`fair_1m.py` + `build_ram.py`, laptop i7-8550U):

| Dataset | Build (8 thr) | Build RAM | B/row | 1-core µs (HH vs FAISS) | 8-thr QPS (HH vs FAISS) |
|---|---|---|---|---|---|
| **landmark-nomic-768** (760K × 768) | **23.1 s** vs 35–38 s | **3,606** vs 4,056 MB | 1,005 vs 829 | 0.974: **78** vs 253 · 0.986: **86** vs 292 · 0.990: **112** vs 699 | **42k / 38k / 29k** vs 25k @ 0.95 |
| **DBpedia-1536** (305K × 1536) | **20.0 s** vs 87.9 s | — | 1,802 vs 1,666 | 0.957: **124** vs 274 · 0.974: **182** vs 337 · 0.979: **278** vs 395 | **25k / 15k / 11k** vs 8.5k / 6.7k / 5.9k |
| **SIFT-1M** (1M × 128) | 21.6–22.6 s vs 8.8 s | **552** vs 569 MB | 244 vs 169 | 0.964: **91** vs 127 · 0.981: **140** vs 195 · 0.985: **200** vs 249 · 0.987: **233** vs 402 | **35k / 23k / 17k / 13k** vs 23k / 15k / 10k / 9k |
| **GloVe-1.18M** (1.18M × 100) | 29.8 s vs 15.1 s | 639 vs 531 MB | 230 vs 134 | 0.82: **129** vs 148 · 0.86: 210 vs 202 · 0.91: 511 vs 336 | **29k / 19k** / 7.4k vs 14k / 14k / 8.8k |
