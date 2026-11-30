# Follow-up prompt: attach-later graph + GloVe build peak RAM (GH #67)

Paste into a new Claude Code session in `ann-prototypes/hyperhull-ivf`. Read `CLAUDE.md` first, especially
"Graph optional? `graph_k=0` vs graph vs FAISS" and "GH #67 build-time proposals".

## Context (2026-11-30, result of the no-graph study)
- `graph_k=0` builds faster at full scale (GloVe-1.18M 29–32 → 5.2–5.5 s, 5.5–6×; DBpedia-305k 10.9 → 6.8 s, 1.6×)
  and costs latency at a fixed recall (GloVe +36–44%; DBpedia +15–19% at R .90, +46–58% at .95/.99; SIFT-100k 2–3×).
- DBpedia: no-graph beats FAISS PQ192x4fs on build, RAM and latency. GloVe: FAISS PQ50x4fs wins peak build RAM
  (1.05 vs 1.88 GB; HyperHull's builder adds ~1.55 GB above its input, independent of the graph) and latency.
- Graph stays the default; `graph_k=0` is the fast-build mode. Cheap graph params are dominated: do not retry.

## Hardware
- Runs are local (i7-8550U, 4 cores / 8 threads, ~10 GB free). Data is in `~/data/ann`. Use hartmut only if it is
  reachable again.
- Laptop timings swing ±6–10% within a session and up to 2.4× on a thermally drifted build (DBpedia 10.9 → 26.4 s).
  Compare only configs run back to back, bracket with the baseline, and read stage timers.
- In zsh, run command sequences through a shell function, not `$VAR` (no word splitting).

## Steps (smallest decisive first)
1. **Build RAM overhead (~1.55 GB above input on GloVe-1.18M and DBpedia-305k, graph or not; FAISS adds 548 MB on
   GloVe).** `bench_fair.py` now reports input / build peak / build extra separately (harness copies excluded). Find
   the builder stage that sets the peak: sample VmRSS per `FastBuild` stage (projection slabs, z, e-means scratch,
   reorder, quantize, ctor). Suspects: z (n·pca_dims·4 B = 606 MB GloVe) coexisting with reordered z / codes.
2. **Attach-later design** (serve the `graph_k=0` index, build the graph in the background):
   - `set_graph` mutates `graph_` without synchronisation: swap an immutable graph via an atomic pointer
     (searches read the pointer once per query), or gate on a published `graph_k_`.
   - `build_router` releases `z_ordered`; a later `build_graph(z=None)` re-projects (cheap at 128-d, costly at
     1536-d). Keeping z costs n·pca_dims·4 B (600 MB GloVe-1.18M, 312 MB DBpedia) — prefer re-projection in slabs.
   - Measure time to first query, graph attach time while serving at 8 thr, and the latency during/after attach.
     Verify with `check_router.py` plus a concurrent search + `set_graph` stress test.
3. **Record:** update `CLAUDE.md`; comment on #67 (ask the user before posting).

## Do not redo
- Cell-batched pools (`graph_method="cells"`) and native NN-descent (`graph_method="descent"`): both lose graph
  recall at equal time.
- Graph param cuts as a "free" speedup: each one loses graph recall (table in CLAUDE.md). The cheap graph here is
  judged on the query frontier, not on graph recall.
- Coarse e-means sampling or epochs: no gain at 1.18M, where the assignment dominates.
- Selection micro-optimisation: identical output, no measurable gain.
- The no-graph / cheap-graph frontier study (results in CLAUDE.md): cheap graph params lose to both alternatives.

## Tooling
- **`experiments/native/sweep_build.py <ds> [--n 0] '<json>' ...`:** process-isolated frontier per config, with
  build, coarse and graph stage s, peak MB and µs at 0.90 / 0.95 / 0.99.
- **`experiments/native/bench_fair.py --hh '<json>' --tag t`:** `build_router` overrides; adds `build_stats` to the
  JSON in `.cache/`.
- **`experiments/native/graph_probe.py`:** graph recall@16 against exact k-NN on 2,000 sampled rows.
- **`experiments/native/selfsearch_bench.py`:** pinned single-thread per-row self-search cost plus a hash of the
  result ids.
- **Correctness:** `uv run python experiments/native/check_router.py`.
- **`bench_fair.py` grid:** widened scans/reranks for every build; `hops=0` added to graph builds, only `hops=0` for
  `graph_k=0`. Full-scale results in `.cache/fair_{glove,dbpedia}_full_*_{g1,ng,fz,g2}.json`.
