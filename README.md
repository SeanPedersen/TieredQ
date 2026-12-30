# TieredQ: Variance-Aware Bit Allocation

TieredQ is a vector quantization algorithm for high recall at low memory usage. It centers vectors, rotates them into a PCA basis, then greedily allocates 0–12 bits per principal component to minimize quantization error.

At the same recall@10, TieredQ needs a median of 42% less RAM and disk space than [RaBitQ](https://github.com/VectorDB-NTU/RaBitQ-Library) and [TurboQuant+](https://github.com/qdrant/qdrant/tree/222b2e44ab1c3f17e8246396ead6558e45041df7/lib/quantization/src/turboquant) at 1, 2, and 4 bits/dim (8–64% across six datasets).

Also includes highly optimized ANN indexes (IVFGraph) that beat [FAISS](https://github.com/facebookresearch/faiss) IVF-PQ+SQ8, [PiPNN](https://github.com/ParAlg/PiPNN) and [ScaNN](https://github.com/google-research/google-research/tree/master/scann) on both build time and QPS at equal recall.

Core TieredQ algorithm:
1. PCA rotation (global or automatic multi-manifold local PCA)
2. Variance-aware greedy bit allocation per principal component
3. Scalar quantization per dimension within the allocated bit budget

- [Blog post](https://seanpedersen.github.io/posts/tieredq/)
- [Benchmark results](benchmark/results/matched-recall-20261227/README.md)
- [C++ API contract](include/tieredq/tieredq.h): ownership, thread safety, row layout, persistence

![Recall@10 versus index size in bits per original dimension for TieredQ, RaBitQ and Qdrant TQ+ on SIFT, GloVe, Landmark-Nomic, DBpedia-Gemini, DBpedia-OpenAI and MS MARCO](benchmark/results/matched-recall-20261227/recall-storage.png)

### RAM, speed and build time at matched recall

Each RaBitQ and Qdrant TQ+ configuration (1, 2 and 4 bits/dim) is compared with a TieredQ index at the same recall@10. TieredQ needed less RAM in all 36 comparisons. RAM saved at the reference's 1 / 2 / 4 bits:

| Dataset | vs RaBitQ | vs Qdrant TQ+ |
| --- | ---: | ---: |
| SIFT1M | 63 / 64 / 50% | 63 / 54 / 45% |
| Landmark-Nomic-768 | 57 / 60 / 48% | 63 / 61 / 47% |
| MS MARCO (Cohere) | 41 / 46 / 43% | 41 / 44 / 38% |
| OpenAI-1536 | 38 / 42 / 37% | 43 / 41 / 31% |
| Gemini-768 | 35 / 41 / 37% | 38 / 43 / 35% |
| GloVe-200 | 34 / 32 / 25% | 23 / 15 / 8% |

| Median at matched recall | vs RaBitQ | vs Qdrant TQ+ |
| --- | ---: | ---: |
| RAM and disk saved | 42% | 42% |
| QPS, 1 thread, single queries | 0.62× (faster in 4/18) | 2.1× (faster in 18/18) |
| QPS, 8 threads, batch 32 | 0.97× (faster in 9/18) | 2.6× (faster in 17/18) |
| Build time | 2.3× as long (faster in 1/18) | 0.73× as long (faster in 12/18) |

Measured on an 8-thread AMD EPYC 7B12 Colab VM (AVX2). [All results and method](benchmark/results/matched-recall-20261227/README.md)

## Install

Install [TieredQ from PyPI](https://pypi.org/project/tieredq/):

```sh
uv add tieredq
# or: pip install tieredq
```

## ANN Index

| Index | Best for | Serving RAM (vs raw SQ8) | Relative speed |
| --- | --- | --- | --- |
| `IVFGraphIndex(final="sq8")` | Highest in-RAM QPS (`graph_k=0` for faster builds) | ~1.2–1.3× | ~57–78k QPS, 0.06–0.07 ms 1T on 760k × 768 |
| `IVFGraphIndex(final="tieredq")` | High-QPS in-RAM search at **1.6–4× less RAM** than SQ8/FP16 | ~0.55–0.8× | ~39–53k QPS, 0.12–0.14 ms 1T on 760k × 768 |
| `TieredQIVFIndex(refine_path=...)` | **Lowest RAM** (1-bit scan codes in RAM + the rest of 4/8-bit codes on NVMe SSD) | ~0.16× in RAM *(w/ SSD)* | 3–11k QPS (file cached in RAM) / 1–3 ms (NVMe) |
| `TieredQIVFIndex` | Simple pure-IVF compressed scan (no graph overhead, optional 2-level router) | ~0.3–0.4× | 1–6k QPS |
| `TieredQIndex` | Exhaustive flat scan / small datasets / codec-only use | Compressed rows | Exact over quantized codes |

### Landmark-Nomic-768 (`760k × 768`, 8-thread i7-8550U, unit-normalized)

Recall@10 uses all 1,000 queries and the supplied exact neighbors. Batch QPS is the best of three runs with eight threads. Single-query latency is the mean over the first 200 queries, one at a time on one thread. [VIBE dataset](https://huggingface.co/datasets/vector-index-bench/vibe/blob/main/landmark-nomic-768-normalized.hdf5)

| Index | Index size | B/vec | Build | R@10 | 8T Batch QPS | 1T Single-Query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IVFGraph` (`fp16`, `eff=1.0`) | 1,277 MiB | 1,761 | 21.8s | 98.17% | 46.0k | 0.15 ms |
| `IVFGraph` (`sq8`, `eff=0.85 / 1.0 / 2.0`) | 723 MiB | 997 | 20.6s | 97.12% / 97.70% / 98.85% | 78.3k / 74.1k / 56.7k | 0.06 / 0.06 / 0.07 ms |
| `IVFGraph` (`sq8, graph_k=0`, `eff=0.9 / 1.7`) | 670 MiB | 923 | 12.5s | 97.54% / 98.80% | 37.6k / 28.7k | 0.16 / 0.23 ms |
| `IVFGraph` (`tq-4b-cos`, `eff=1.0 / 2.0`) | 450 MiB | 620 | 29.7s | 97.10% / 98.11% | 48.2k / 39.4k | 0.12 / 0.14 ms |
| `IVFGraph` (`tq-3b-cos`, `eff=2.0`) | 380 MiB | 524 | 29.5s | 97.28% | 41.0k | 0.14 ms |
| `IVFGraph` (`tq-2b-cos`, `eff=1.0`) | 308 MiB | 425 | 28.5s | 94.32% | 52.6k | 0.12 ms |
| `TieredQIVF` `refine_path` (`1b→4b-cos`, `np=32`) | 295 MiB *(83 MiB w/ SSD)* | 406 | 43.5s | 98.40% | 5.4k | 0.93 ms |
| `TieredQIVF` `refine_path` (`1b→8b-cos`, `np=32`) | 573 MiB *(83 MiB w/ SSD)* | 790 | 57.3s | 99.39% | 5.6k | 0.84 ms |
| `TieredQIVF` (`3b-cos`, `np=64`) | 222 MiB | 305 | 27.2s | 96.08% | 1.4k | 2.32 ms |
| [FAISS](https://github.com/facebookresearch/faiss) `IVF1024,PQ96x4fs,Refine(SQ8)` (`np=32,kf=32` / `np=64,kf=64`) | 602 MiB | 829 | 33.0s | 97.8% / 98.7% | 12.7k / 7.9k | 0.40 / 0.62 ms |
| [PiPNN](https://github.com/ParAlg/PiPNN) (UINT8, `(degree, beam)=(48, 32) / (24, 48)`) | 753 MiB | 1,038 | 110.2s | 97.15% / 97.55% | 25.3k / 21.8k | 0.19 / 0.24 ms |
| [PiPNN](https://github.com/ParAlg/PiPNN) (FP32, `beam=32 / 48`) | 2,425 MiB | 3,342 | 112.2s | 98.03% / 99.17% | 12.2k / 9.0k | 0.22 / 0.27 ms |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) (autopilot, BF16 rerank, `leaves=32 / 48`) | 1,418 MiB | 1,955 | 560.1s | 97.13% / 98.02% | 10.8k / 9.3k | 0.77 / 0.86 ms |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) (tuned AH + BF16 rerank, `leaves=16 / 24`) | 1,263 MiB | 1,740 | 56.9s | 97.23% / 98.13% | 15.9k / 10.4k | 0.42 / 0.54 ms |

The `IVFGraph` SQ8 and TieredQ rows (with a graph) and the `TieredQIVF` `refine_path` rows were re-measured on 2026-12-29 (best batch of five runs, median single-query latency). Their `IVFGraph` single-query latencies were measured again later that day through the C++ API after faster query preparation, as the median of three runs pinned to one core. The other rows and the ratios below are from the 2026-12-15 session.

At ~97.1% recall in that session, `IVFGraph` SQ8 delivered **2.3×** PiPNN UINT8's batch QPS, **3.6×** tuned ScaNN's batch QPS, and lower single-query latency (**0.14 ms** vs PiPNN's **0.19 ms**), with an **18.1s** build (**6.1×** faster than PiPNN, **3.1×** faster than tuned ScaNN). With `graph_k=0`, build drops to **12.5s** at **37.6k QPS** (`0.16 ms` 1T, 97.54% recall, **670 MiB**).

All methods ran on the same 8-thread i7-8550U host ([benchmark scripts](benchmark/experiments/landmark_ann), [baseline run logs](benchmark/results/landmark-ann-20261215)).

PiPNN uses upstream commit `443a328`, squared L2, one clustering tree with fanout `10,3`, a 1,024-point leaf limit, `alpha=1.13`, and a build degree limit of 64 (FP32 search degree 24; UINT8 dataset-wide scalar quantizer, prequantized queries). ScaNN 1.4.2 runs its `autopilot` configuration (dot product, BF16 reranking) and a tuned configuration: squared L2, a 1,024-leaf tree trained on 100,000 rows, LUT16 asymmetric hashing (4 dims/block), and BF16 reranking of 64 candidates. The tuned configuration is the fastest of a seven-config sweep at equal recall. ScaNN's INT8 reranking caps Recall@10 near 97.4% on this dataset even though its candidate lists contain every true neighbor ([INT8 run](benchmark/results/landmark-ann-20261215/scann.log)). Tuned ScaNN reaches 99.2% at 8.4k QPS (`leaves=32`, 128 candidates).

On DBpedia-1536 (305k) and SIFT-1M, `IVFGraphIndex(final="sq8")` reaches **1.8–2.9×** and **1.5–1.6×** the throughput of FAISS `IVF1024,PQ{d/8}x4fs,Refine(SQ8)`, respectively.

## Python

### `IVFGraphIndex` (Fastest In-RAM ANN)

A two-level PCA-space IVF combined with a CSR RNG navigable graph and a selectable Stage-2 final store (`"sq8"`, `"fp16"`, or `"tieredq"`). Routing uses L2 — normalize rows and queries for cosine similarity.

**How it works:**
1. **Build:** Learns a top-`pca_dims` (128–256) PCA basis, clusters vectors into chain-ordered coarse lists × fine cells, quantizes fine centroids and residuals (`z - c`) into bit-plane 4-bit codes, encodes the Stage-2 store (`"sq8"`, `"fp16"`, or `"tieredq"`), and builds a CSR RNG-pruned graph (`graph_k` max degree) with 4-bit PCA navigation codes when `dimensions > pca_dims`.
2. **Search (default):** Projects queries into PCA space, shortlists coarse lists and fine cells (2-bit MSB → 4-bit suffix), seeds candidates via 2-bit residual sketches, walks the RNG graph with a best-first beam (`ef`), and reranks top candidates on the Stage-2 store.
3. **Pure IVF mode (`graph_k=0`):** Skips the graph and runs a 2-bit MSB sketch pass → 4-bit sketch refinement → Stage-2 rerank.

```python
from tieredq import IVFGraphIndex

# Peak QPS (SQ8 final store, default)
index = IVFGraphIndex.build(vectors, final="sq8")

# Compact high-QPS (TieredQ final store: 1.6-4x less RAM than SQ8/FP16 IVFGraph)
index_tq = IVFGraphIndex.build(
    vectors,
    final="tieredq",
    final_code_bits=3 * vectors.shape[1],  # default: 2 * d
    final_metric="cosine",                 # "l2" (default), "cosine", or "ip"
)

scores, ids = index_tq.search(queries, k=10, effort=1.0)  # scores: -|q - x|^2
blob = index_tq.serialize()
loaded = IVFGraphIndex.deserialize(blob)
```

`IVFGraphIndex` has the same `add`, `add_with_ids`, `remove`, `contains`, `allowlist=`, `prepare_filter`, `compact`, `save` and `load` as the other indexes, with these differences:

- Every search scores all rows added since the build, so call `compact()` once `index.added_rows` is more than a few percent: on Landmark-768 (200k rows), 1% added rows cost about 1.7x the latency and 10% about 20x.
- `compact()` needs no vectors for any `final`. The trained model and the stored codes stay, so scores do not change, and only the graph around added and deleted rows is repaired.
- `index.clipped_rows` counts added `sq8` rows far outside the trained value range; build a new index when it grows.
- Small allow lists are scored exactly. The slowest filters allow around 5% of the rows (6-11x the unfiltered latency).

Key `IVFGraphIndex.build` options (keyword-only after `rows`):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `final` | `"sq8"` | Stage-2 store: `"sq8"` (`d` B/row), `"fp16"` (`2d` B/row), or `"tieredq"` (compressed TieredQ codes). |
| `final_code_bits` | `None` | Bit budget for `final="tieredq"` (`None` → `2 * d`, max `8 * d`). |
| `final_metric` | `"l2"` | TieredQ final metric: `"l2"` preserves `-|q - x|^2` for any data; `"cosine"`/`"ip"` use `variance^1.5` allocation (no `d+1` lift) for unit-normalized embeddings. |
| `graph_k` | `24` | Max RNG graph degree per row (`0` skips graph construction for faster builds and uses pure two-level IVF search). |
| `pca_dims` | `None` | PCA subspace width (`None` → `clamp(ceil64(d), 128, 256)`). |
| `coarse_lists` | `None` | Coarse IVF list count (`None` → power of two nearest `sqrt(N)`). |
| `projections` | `None` | Build projection cache: `"fp32"`, `"fp16"`, or `"stream"` (`None` picks `"stream"` when `d <= 2 * pca_dims`, else `"fp16"`). |

The TieredQ final store always uses one manifold, which keeps query projection batched.

Search takes `effort=1.0` (scales beam `ef`, seeding cells, and `rerank` automatically; inspect with `index.search_params(effort)` or override any width explicitly).

### `TieredQIVFIndex` (Compressed IVF, Optional SSD Tier)

Single-tier compressed IVF without graph memory. Scales list count (`automatic_lists`), automatically selects multi-manifold local PCA when beneficial (`manifolds=0`), switches to mini-batch e-means and a two-level compressed router at ≥8,192 lists, and supports exact or statistical range-checkpoint pruning via `TieredQPruning(confidence=8)`.

```python
from tieredq import TieredQIVFIndex, TieredQPruning

ivf = TieredQIVFIndex(dimensions=d, code_bits=2 * d, metric="cosine")  # manifolds=0 (auto), 1 (single), or 2..16
ivf.build(vectors)
scores, ids = ivf.search(queries, k=10, nprobe=32, pruning=TieredQPruning(confidence=8))
ivf.save("ivf.tq")
```

Codes wider than about 2 bits per dimension are split: the scan reads their leading bits and the best `candidates=` rows are refined with the rest. The split is automatic; `scan_bits=` sets it.

**Lowest RAM:** `refine_path=` keeps only the scanned bits (`scan_bits=`, 1 per dimension by default) in RAM. The rest is a file on NVMe SSD (`io_uring` direct reads on Linux), which refines the best `max(40, 2k)` candidates. Builds accept float32 arrays, memory-mapped SQ8 stores (`codes=`, `scales=`, `offsets=`), or a chunk `loader=`.

```python
index = TieredQIVFIndex(dimensions=d, code_bits=8 * d, metric="cosine", refine_path="/nvme/refine.rows")
index.build(vectors)                                      # writes and attaches the file
index.attach_refine("/nvme/refine.rows", reads="direct")  # optional: 32 concurrent reads that bypass the page cache
scores, ids = index.search(queries, k=10, nprobe=64)

index.save("ivf.tq")                                      # load() attaches the file again; or load(path, refine_path=...)
```

Rows have `uint64` ids and can change after the build:

```python
ivf.add_with_ids(vectors, ids)       # or add(vectors): the ids after the largest one ever used
ivf.remove(ids)                      # one id -> bool, an array -> number removed
42 in ivf, ivf.contains(ids)
scores, ids = ivf.search(queries, k=10, nprobe=64, allowlist=allowed_ids)  # or ivf.prepare_filter(allowed_ids)
```

The first `add` trains and builds the index; later rows use that codec and those lists. Searches return `min(k, len(index))` results per query (or `min(k, allowed ids)`), and `save` keeps ids, deletions and added rows. `to_bytes()`, `from_bytes(data)` and pickle work on all three index classes. `drift()` tells when to `compact()` (shares of rows added and deleted since) and when to rebuild from the vectors: `distance_ratio` well above 1 means added rows no longer fit the trained model, and `grown_share` how far the index outgrew its training. `compact()` drops deleted rows and packs added ones into their lists, which restores the RAM and speed of a fresh build. With `refine_path`, the refine rows of added vectors stay in RAM until `compact()` writes and attaches a new file next to the old one (`refine.1.rows`). A saved index still needs the old file: `save()` the index, then delete it. Attaching a file that was written for another index or build raises an error.

Optional exact final stage: `index.attach_exact(sq8_codes_or_path, scales, offsets, finals=16)`. To keep the refine rows in your own store (database, object storage), create the index with `store_refine=False`, store `encode_refine(vectors)`, and call `ids = index.candidates(queries, 50, nprobe=64)` and `index.rescore(queries, ids, fetched_rows, k=10)`. Files saved by the former `TieredQNestedIVFIndex` must be rebuilt.

### `TieredQIndex` (Flat Codec & Exhaustive Scan)

```python
from tieredq import TieredQIndex

index = TieredQIndex(dimensions=d, code_bits=2 * d, metric="cosine")  # "ip", "cosine", or "l2"
index.add(vectors)  # first add trains on a seeded sample (up to 32,768 rows)
scores, ids = index.search(queries, k=10)
index.save("flat.tq")
```

`add_with_ids`, `remove`, `contains`, `allowlist=`, `prepare_filter` and `compact()` work as on `TieredQIVFIndex`; `search` returns `uint64` ids.

Key options: `mode="fast" | "full"`, `metric="ip" | "cosine" | "l2"`, `manifolds=0` (`0` = auto, `1` = single global PCA, `2..16` = explicit local manifolds), `fine_tiers=True` (enables 9–12 bit Lloyd-Max training on top PCA ranks up to `max_tier_bits=12`; wide tiers >4 bits always serve through unified per-tier `FastFine` ≤4-bit nibble scanning with exact Pass-2 candidate rescoring, while `mode="full"` scores bit-planes directly), `allocation_power=None`, `scale_search_stride=1`. With `manifolds=0`, training selects `M ∈ {1, 2, 4, 8}` by comparing held-out distortion savings against exact serving RAM overhead (gaining +1.3–6.3 pt R@10 at matched RAM on SIFT-1M and +0.2–0.9 pt on Landmark-Nomic-768 while staying at `M=1` on isotropic or high-`d`/low-`N` sets like GloVe and DBpedia). Optional ranking-trained projections can be installed via `set_query_decoder(...)` on `TieredQIndex` and `TieredQIVFIndex` (not persisted across `save()`/`load()`; rejects fine-tier prefix models and multi-manifold models).

## Rust

The repository includes [Rust codec bindings](bindings/rust/README.md) for training, encoding, reconstruction, and inner-product scoring on Linux.

## C++

Requires CMake 3.18+ and a C++20 compiler (zero external BLAS, LAPACK, or OpenMP dependencies; compiles cleanly with GCC or Clang, and with `ftlc` on x86-64 Linux; on ARM, including Macs, use GCC or Clang, as `ftlc` 0.5.5 has no `arm_neon.h`). `liburing` is optional on Linux for concurrent SSD tier reads.

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix /desired/prefix
```

Link `TieredQ::TieredQ` via `find_package(TieredQ CONFIG REQUIRED)` or `FetchContent`. Headers live under `<tieredq/...>`:

- `<tieredq/ivf_graph.h>` — `tq::IVFGraphIndex` (`IVFGraphFinal::sq8`, `fp16`, `tieredq`)
- `<tieredq/tieredq.h>` — `tq::TieredQ`, `tq::TieredQIndex`, `tq::TieredQIVFIndex`
- `<tieredq/tieredq_rows.h>` — `tq::TieredQRowSource`, `tq::TieredQMemoryRows`, `tq::TieredQFileRows` (`io_uring`), `tq::TieredQSQ8Rows`

```cpp
#include <tieredq/ivf_graph.h>

tq::IVFGraphConfig cfg;
cfg.dimensions = d;
cfg.final_stage = tq::IVFGraphFinal::tieredq;
cfg.final_code_bits = 3 * d;
cfg.final_metric = tq::TieredQMetric::cosine;

auto index = tq::IVFGraphIndex::build(cfg, rows, count);
index.search(queries, nq, /*k=*/10, /*effort=*/1.0, scores, ids);
```


## Benchmarks

See the [latest results against RaBitQ and Qdrant TQ+](benchmark/results/matched-recall-20261227/README.md) and [benchmark/README.md](benchmark/README.md) for the benchmark tools.

---

Disclaimer: everything but the core idea (TieredQ) was created using coding agents (Neon, Opus, GPT et al).
