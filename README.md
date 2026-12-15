# TieredQ: Variance-Aware Bit Allocation

TieredQ is a vector quantization algorithm that dynamically allocates bits per PCA dimension for high recall at low memory footprints. It centers and rotates vectors into a PCA basis, then greedily allocates 0–8 (or up to 12) bits per principal component to minimize quantization error - matching recall per bit at ~36–52% less RAM and disk than RaBitQ and TurboQuant at 1–4 bits/dim. Includes C++20/Python ANN indexes that beat [FAISS](https://github.com/facebookresearch/faiss) IVF-PQ+SQ8, [PiPNN](https://github.com/ParAlg/PiPNN) and [ScaNN](https://github.com/google-research/google-research/tree/master/scann) on both build time and QPS at equal recall.

Core algorithm:
1. PCA rotation
2. Variance-aware greedy bit allocation per principal component
3. Scalar quantization per dimension within the allocated bit budget

- [Blog post](https://seanpedersen.github.io/posts/tieredq/)
- [Benchmark report](docs/benchmark-report.md)
- [C++ integration guide](integration.md)

![Recall@10 versus serialized bits per original dimension for TieredQ, RaBitQ and Qdrant TQ+ across six datasets](benchmark/results/issue4-current-20261105/recall-storage.png)

### Build time at equal recall

TieredQ's bit budget is tuned to match each reference's Recall@10 at 1, 2 and 4 bits/dim (mean of 3 seeds). Build time = training + encoding + packing (seed 0, 8 codec threads, i9-7980XE). Faster build per pair in **bold**. Source: [`equal-recall.csv`](benchmark/results/issue4-current-20261105/equal-recall.csv) and [`all-timing.csv`](benchmark/results/issue4-current-20261105/all-timing.csv).

| Dataset | Ref bits/dim | R@10 target (RaBitQ / TQ+) | RaBitQ | TieredQ @ RaBitQ R@10 | TQ+ | TieredQ @ TQ+ R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT1M | 1 | 0.250 / 0.269 | **0.11s** | 0.83s | 2.69s | **0.87s** |
| SIFT1M | 2 | 0.548 / 0.561 | 1.54s | **0.92s** | 3.42s | **0.93s** |
| SIFT1M | 4 | 0.845 / 0.853 | 2.71s | **1.39s** | 4.40s | **1.44s** |
| GloVe-200 1M | 1 | 0.406 / 0.356 | **0.19s** | 1.84s | 4.20s | **1.63s** |
| GloVe-200 1M | 2 | 0.653 / 0.623 | 3.40s | **2.16s** | 5.25s | **2.08s** |
| GloVe-200 1M | 4 | 0.881 / 0.882 | 5.86s | **3.58s** | 6.67s | **3.61s** |
| Gemini-768 99K | 1 | 0.722 / 0.698 | **0.06s** | 1.14s | 1.64s | **1.11s** |
| Gemini-768 99K | 2 | 0.855 / 0.840 | **1.13s** | 1.30s | 2.03s | **1.29s** |
| Gemini-768 99K | 4 | 0.952 / 0.952 | **1.94s** | 2.00s | 2.64s | **1.96s** |
| OpenAI-1536 100K | 1 | 0.814 / 0.814 | **0.11s** | 1.97s | 3.23s | **1.97s** |
| OpenAI-1536 100K | 2 | 0.901 / 0.905 | 2.45s | **2.29s** | 4.14s | **2.48s** |
| OpenAI-1536 100K | 4 | 0.967 / 0.972 | **4.22s** | 4.33s | 5.40s | **4.64s** |
| OpenAI-1536 1M | 1 | 0.830 / 0.827 | **0.97s** | 8.28s | 30.4s | **8.01s** |
| OpenAI-1536 1M | 2 | 0.910 / 0.910 | 24.5s | **12.8s** | 39.4s | **12.8s** |
| OpenAI-1536 1M | 4 | 0.970 / 0.972 | 41.5s | **29.2s** | 50.5s | **30.4s** |
| MS MARCO-1M | 1 | 0.762 / 0.755 | **0.75s** | 5.61s | 21.1s | **5.59s** |
| MS MARCO-1M | 2 | 0.873 / 0.872 | 15.7s | **7.74s** | 26.2s | **7.74s** |
| MS MARCO-1M | 4 | 0.957 / 0.962 | 26.8s | **15.6s** | 33.5s | **16.4s** |

## Install

Install [TieredQ from PyPI](https://pypi.org/project/tieredq/):

```sh
uv add tieredq
# or: pip install tieredq
```

## Choosing an Index

| Index | Best for | Serving RAM (vs raw SQ8) | Relative speed |
| --- | --- | --- | --- |
| `IVFGraphIndex(final="sq8")` | Highest in-RAM QPS among TieredQ indexes (`graph_k=0` for a faster build) | ~1.2–1.3× | Fastest (~46–56k QPS at 97.2–97.6% recall on 760k × 768) |
| `IVFGraphIndex(final="tieredq")` | High-QPS in-RAM search at **1.6–4× less RAM** than SQ8/FP16 `IVFGraphIndex` | ~0.6–0.8× | ~70–80% of SQ8 batched (~42–45k QPS) |
| `TieredQNestedIVFIndex` | **Lowest RAM** (1-bit prefix IVF in RAM + 4/8-bit suffix tier on NVMe SSD) | ~0.16× in RAM *(w/ SSD)* | 1–6k QPS (in-RAM tier) / 1–3 ms (NVMe) |
| `TieredQIVFIndex` | Simple pure-IVF compressed scan (no graph overhead, optional 2-level router) | ~0.3–0.4× | 1–6k QPS |
| `TieredQIndex` | Exhaustive flat scan / small datasets / codec-only use | Compressed rows | Exact over quantized codes |
| `TieredQIVFFlatIndex` | Exact FP32/SQ8 IVF search and all-rows `knn_graph()` (UMAP / t-SNE) | 1× SQ8 or FP32 | Batch GEMM |

### Landmark-Nomic-768 (`760k × 768`, 8-thread i7-8550U, unit-normalized)

Recall@10 uses all 1,000 queries and the supplied exact neighbors. Batch QPS is the best of three runs with eight threads. Single-query latency is the mean over the first 200 queries, one at a time on one thread. [VIBE dataset](https://huggingface.co/datasets/vector-index-bench/vibe/blob/main/landmark-nomic-768-normalized.hdf5)

| Index | Index size | B/vec | Build | R@10 | 8T Batch QPS | 1T Single-Query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IVFGraph` (`fp16`, `eff=1.0`) | 1,283 MiB | 1,769 | 35.4s | 98.18% | 45.8k | 0.29 ms |
| `IVFGraph` (`sq8`, `eff=0.85 / 1.0 / 2.0`) | 729 MiB | 1,005 | 32.5s | 97.12% / 97.63% / 98.85% | 55.7k / 45.7k / 33.2k | 0.26 / 0.28 / 0.32 ms |
| `IVFGraph` (`sq8, graph_k=0`, `eff=0.9 / 1.7`) | 676 MiB | 931 | 23.1s | 97.70% / 98.81% | 37.6k / 25.1k | 0.30 / 0.35 ms |
| `IVFGraph` (`tq-4b-cos`, `eff=1.0 / 2.0`) | 456 MiB | 628 | 33.4s | 97.1% / 98.1% | 41.8k / 35.8k | 0.43 / 0.44 ms |
| `IVFGraph` (`tq-3b-cos`, `eff=1.0 / 2.0`) | 386 MiB | 532 | 33.5s | 96.4% / 97.3% | 42.8k / 36.2k | 0.41 / 0.43 ms |
| `IVFGraph` (`tq-2b-cos`, `eff=1.0`) | 316 MiB | 435 | 32.8s | 94.2% | 44.8k | 0.41 ms |
| `TieredQNestedIVF` (`1b→4b-cos`, `np=32`) | 293 MiB *(90 MiB w/ SSD)* | 404 | 40.3s | 97.4% | 4.9k | 0.98 ms |
| `TieredQNestedIVF` (`1b→8b-cos`, `np=32`) | 584 MiB *(90 MiB w/ SSD)* | 805 | 47.6s | 99.2% | 4.7k | 1.03 ms |
| `TieredQIVF` (`3b-cos`, `np=64`) | 222 MiB | 306 | 30.7s | 96.2% | 1.3k | 2.13 ms |
| [FAISS](https://github.com/facebookresearch/faiss) `IVF1024,PQ96x4fs,Refine(SQ8)` (`np=32,kf=32` / `np=64,kf=64`) | 602 MiB | 829 | 33.0s | 97.8% / 98.7% | 12.7k / 7.9k | 0.40 / 0.62 ms |
| [PiPNN](https://github.com/ParAlg/PiPNN) (UINT8, `(degree, beam)=(48, 32) / (24, 48)`) | 753 MiB | 1,038 | 110.2s | 97.15% / 97.55% | 25.3k / 21.8k | 0.19 / 0.24 ms |
| [PiPNN](https://github.com/ParAlg/PiPNN) (FP32, `beam=32 / 48`) | 2,425 MiB | 3,342 | 112.2s | 98.03% / 99.17% | 12.2k / 9.0k | 0.22 / 0.27 ms |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) (AH + INT8, `leaves=48 / 128`) | 848 MiB | 1,168 | 48.9s | 97.06% / 97.34% | 4.5k / 1.9k | 1.38 / 3.02 ms |

At about 97.1% recall, IVFGraph SQ8 delivered **2.2×** PiPNN UINT8's batch QPS and **12.4×** ScaNN INT8's batch QPS. Build times were **32.5s**, **110.2s**, and **48.9s**, respectively. PiPNN took **0.19 ms** per single query versus IVFGraph's **0.26 ms**. At around 97.6% recall, IVFGraph SQ8 had **2.1×** PiPNN UINT8's batch QPS at **729 MiB** and **753 MiB**, respectively.

With `graph_k=0`, the IVFGraph SQ8 build took **23.1s**, down **29%** from **32.5s** with the graph. The graphless index reached **37.6k QPS at 97.70% recall** using **676 MiB**. At 97.55% recall, PiPNN UINT8 reached **21.8k QPS** using **753 MiB** and took **110.2s** to build.

The earlier README recorded an **8.8s** graphless build under its original benchmark conditions. The current row comes from the rerun with the thread settings recorded below. [Earlier benchmark table](https://github.com/SeanPedersen/TieredQ/blob/19f133a/README.md#L61)

The benchmark ran IVFGraph SQ8 and FP16, PiPNN and ScaNN sequentially on the same eight logical CPUs. IVFGraph verified eight OpenMP workers and eight BLAS threads for build stages that call BLAS directly, using the pthread build of OpenBLAS 0.3.29. PiPNN verified eight Parlay workers. ScaNN used eight training and eight parallel search threads. The TieredQ-compressed and FAISS rows are from earlier runs on the same host. [Benchmark scripts](benchmark/experiments/landmark_ann), [run logs](benchmark/results/landmark-ann-20261215)

PiPNN uses upstream commit `443a328`, squared L2, one clustering tree with fanout `10,3`, a 1,024-point leaf limit, `alpha=1.13`, and a build degree limit of 64. FP32 uses a search degree limit of 24. UINT8 uses PiPNN's built-in dataset-wide scalar quantizer. Build time includes base-vector conversion, and search runs on prequantized queries. Its size includes the in-memory graph allocation and the vectors required for search.

ScaNN 1.4.2 uses squared L2, a 1,024-leaf tree trained on 50,000 rows, LUT16 asymmetric hashing with two dimensions per block, and INT8 reranking of 128 candidates. Its size is the sum of its serialized index files. The tested search settings reached up to 97.36% recall.

In the earlier FAISS comparison on this host, `IVFGraphIndex(final="sq8")` reached **1.8–2.9×** the search throughput of FAISS `IVF1024,PQ{d/8}x4fs,Refine(SQ8)` on DBpedia-1536 (305k, 4.4× faster build) and **1.5–1.6×** on SIFT-1M.

## Python

### `IVFGraphIndex` (Fastest In-RAM ANN)

A two-level PCA-space IVF combined with a CSR RNG navigable graph and a selectable Stage-2 final store (`"sq8"`, `"fp16"`, or `"tieredq"`). Routing uses L2 — normalize rows and queries for cosine similarity.

**How it works:**
1. **Build:** Learns a top-`pca_dims` (128–256) PCA basis, clusters vectors in PCA space into coarse lists × fine cells via e-means (chain-ordered in memory for cache locality), and quantizes fine centroids and per-vector residuals (`z - c`) into bit-plane 4-bit codes (with outside-PCA energy). Encodes the Stage-2 store (`"sq8"`, `"fp16"`, or `"tieredq"`), then builds a CSR RNG-pruned graph (`graph_k` max degree) via a fast IVF self-search + reverse-edge merge (plus compact 4-bit PCA `nav_q4` navigation codes when `dimensions > pca_dims`).
2. **Search (with graph, default):** Projects queries into PCA space, ranks coarse lists on the leading `coarse_dims` (64) dims, ranks shortlisted fine cells (2-bit MSB pass → 4-bit suffix), seeds a small candidate pool via 2-bit MSB residual sketches, walks the RNG graph with a best-first beam (`ef`) on `nav_q4` (high-dim) or the Stage-2 store (low-dim), and reranks the top candidates on the Stage-2 final store.
3. **Pure IVF mode (`graph_k=0`):** Skips the graph and runs a 2-bit MSB sketch pass → 4-bit exact sketch refinement → Stage-2 rerank.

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

Key `IVFGraphIndex.build` options (keyword-only after `rows`):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `final` | `"sq8"` | Stage-2 store: `"sq8"` (`d` B/row), `"fp16"` (`2d` B/row), or `"tieredq"` (`final_code_bits / 8 + 5` B/row). |
| `final_code_bits` | `None` | Bit budget for `final="tieredq"` (`None` → `2 * d`, max `8 * d`). |
| `final_metric` | `"l2"` | TieredQ final metric: `"l2"` preserves `-|q - x|^2` for any data; `"cosine"`/`"ip"` use `variance^1.5` allocation (no `d+1` lift) for unit-normalized embeddings. |
| `graph_k` | `24` | Max RNG graph degree per row (`0` skips graph construction for faster builds and uses pure two-level IVF search). |
| `pca_dims` | `None` | PCA subspace width (`None` → `clamp(ceil64(d), 128, 256)`). |
| `coarse_lists` | `None` | Coarse IVF list count (`None` → power of two nearest `sqrt(N)`). |
| `projections` | `None` | Build projection cache: `"fp32"`, `"fp16"`, or `"stream"` (`None` picks `"stream"` when `d <= 2 * pca_dims`, else `"fp16"`). |

Search takes `effort=1.0` (scales beam `ef`, seeding cells, and `rerank` automatically; inspect with `index.search_params(effort)` or override any width explicitly).

### `TieredQNestedIVFIndex` (Lowest RAM / SSD Refinement)

Keeps a compact 1-bit prefix IVF in RAM and rescores the top candidates (`max(40, 2k)`) from a nested refinement tier stored in RAM or on NVMe SSD (`io_uring` direct reads on Linux). Accepts float32 arrays, memory-mapped SQ8 stores (`codes=`, `scales=`, `offsets=`), or a chunk `loader=`.

```python
from tieredq import TieredQNestedIVFIndex

# Defaults: 1-bit prefix in RAM, automatic lists & router, 8-bit fine-tier suffix
index = TieredQNestedIVFIndex.build(vectors, metric="cosine")
index.write_tier("/nvme/tier.rows", vectors)           # or attach_tier(index.encode_tier(vectors)) for RAM
index.attach_tier("/nvme/tier.rows", reads="direct")   # 32 concurrent reads via io_uring
scores, ids = index.search(queries, k=10, nprobe=64)

index.save("nested.tq")                                # re-attach tier after load()
```

Optional exact final stage: `index.attach_exact(sq8_codes_or_path, scales, offsets, finals=16)`. For external stores (databases/object storage), call `ids = index.candidates(queries, 50, nprobe=64)` and `index.rescore(queries, ids, fetched_rows, k=10)`.

### `TieredQIVFIndex` (Pure Compressed IVF)

Single-tier compressed IVF without graph memory. Automatically scales list count (`automatic_lists`), switches to mini-batch e-means with restricted assignment and a two-level compressed router at ≥8,192 lists, and supports exact or statistical range-checkpoint pruning via `TieredQPruning(confidence=8)`.

```python
from tieredq import TieredQIVFIndex, TieredQPruning

ivf = TieredQIVFIndex(dimensions=d, code_bits=2 * d, metric="cosine")
ivf.build(vectors)
scores, ids = ivf.search(queries, k=10, nprobe=32, pruning=TieredQPruning(confidence=8))
ivf.save("ivf.tq")
```

### `TieredQIndex` (Flat Codec & Exhaustive Scan)

```python
from tieredq import TieredQIndex

index = TieredQIndex(dimensions=d, code_bits=2 * d, metric="cosine")  # "ip", "cosine", or "l2"
index.add(vectors)  # first add trains on a seeded sample (up to 32,768 rows)
scores, ids = index.search(queries, k=10)
index.save("flat.tq")
```

Key options: `mode="fast" | "full"`, `metric="ip" | "cosine" | "l2"`, `fine_tiers=True` (up to `max_tier_bits=12` on top PCA ranks at the same byte budget), `exact_fast_scores=False`, `allocation_power=None`, `scale_search_stride=1`. Optional ranking-trained projections can be installed via `set_query_decoder(...)` on `TieredQIndex`, `TieredQIVFIndex`, and `TieredQNestedIVFIndex`.

### `TieredQIVFFlatIndex` (Exact IVF & All-Rows k-NN Graph)

Exact FP32 or SQ8 (`storage="sq8"`) IVF index with a list-major GEMM engine and `knn_graph(k, nprobe=...)` for building all-rows k-NN graphs (e.g., UMAP/t-SNE).

## Rust

The repository includes [Rust codec bindings](bindings/rust/README.md) for training, encoding, reconstruction, and inner-product scoring on Linux.

## C++

Requires CMake 3.18+, a C++20 compiler, OpenMP, and BLAS/LAPACK (OpenBLAS or MKL recommended). `liburing` is optional for concurrent SSD tier reads.

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix /desired/prefix
```

Link `TieredQ::TieredQ` via `find_package(TieredQ CONFIG REQUIRED)` or `FetchContent`. Headers live under `<tieredq/...>`:

- `<tieredq/ivf_graph.h>` — `tq::IVFGraphIndex` (`IVFGraphFinal::sq8`, `fp16`, `tieredq`)
- `<tieredq/tieredq.h>` — `tq::TieredQ`, `tq::TieredQIndex`, `tq::TieredQIVFIndex`
- `<tieredq/tieredq_nested.h>` — `tq::TieredQNestedIVFIndex`
- `<tieredq/tieredq_ivf_flat.h>` — `tq::TieredQIVFFlatIndex`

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

See [integration.md](integration.md) for memory layouts, threading (`OMP_NUM_THREADS`), ownership, and CMake integration details.

## Benchmarks

See [benchmark/README.md](benchmark/README.md) for reproducible CPU codec comparisons against RaBitQ on SIFT-1M, GloVe-200, and OpenAI-1536, and [docs/benchmark-report.md](docs/benchmark-report.md) for full results.

---

Disclaimer: everything but the core idea (TieredQ) was created using coding agents (Neon, Opus, GPT et al).
