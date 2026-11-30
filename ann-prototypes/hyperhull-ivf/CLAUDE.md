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
