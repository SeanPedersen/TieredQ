# TieredQ: Variance-Aware Bit Allocation

TieredQ is a vector quantization algorithm for high recall at low memory usage. It centers vectors, rotates them into a PCA basis, then greedily allocates 0–12 bits per principal component to minimize quantization error.

At the same recall@10, TieredQ needs a median of 42% less RAM and disk space than [RaBitQ](https://github.com/VectorDB-NTU/RaBitQ-Library) and [TurboQuant+](https://github.com/qdrant/qdrant/tree/222b2e44ab1c3f17e8246396ead6558e45041df7/lib/quantization/src/turboquant) at 1, 2, and 4 bits/dim (8–64% across six datasets).

It includes ANN indexes for search in RAM and from SSD. The fastest, `IVFGraphIndex`, beats [FAISS](https://github.com/facebookresearch/faiss) IVF-PQ+SQ8, [PiPNN](https://github.com/ParAlg/PiPNN) and [ScaNN](https://github.com/google-research/google-research/tree/master/scann) on both build time and QPS at equal recall on Landmark-Nomic-768 ([results](#landmark-nomic-768)).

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

## ANN Indexes

**Which one to use:** take `IVFGraphIndex` for speed: `final="sq8"` is the fastest, `final="tieredq"` needs about half its RAM. Take `TieredQIVFIndex` with `refine_path=` for the lowest RAM: it keeps about 1 bit per dimension in RAM and the rest in a file on SSD, and still reaches over 99% recall. Without an SSD, `TieredQIVFIndex` in RAM is the fallback for tight memory: much slower than the graph, but with higher recall at equal RAM. `TieredQIndex` scans every row and suits small collections.

| Index | Best for | RAM vs raw SQ8 | Batch QPS | Single query |
| --- | --- | ---: | ---: | ---: |
| `IVFGraphIndex(final="sq8")` | Speed | 1.3× | 57–78k | 0.06–0.07 ms |
| `IVFGraphIndex(final="tieredq")` | Speed with less RAM | 0.55–0.8× | 39–53k | 0.12–0.14 ms |
| `TieredQIVFIndex(refine_path=...)` | Lowest RAM, with an SSD | 0.15–0.2× | 1.3–2.1k | 2–4 ms |
| `TieredQIVFIndex` | Low RAM without an SSD | 0.3–0.55× | 1–6k | 0.6–3 ms |
| `TieredQIndex` | Small collections, codec use | 0.3–0.65× | 0.4k | 6 ms |

Measured on the 760k × 768 dataset below. The `refine_path` row reads from SSD; with the file cached by the OS it reaches 2–5k QPS.

### Landmark-Nomic-768

760k × 768, unit-normalized, on an 8-thread i7-8550U. Recall@10 is over all 1,000 queries; batches use eight threads, single queries one. [Dataset](https://huggingface.co/datasets/vector-index-bench/vibe/blob/main/landmark-nomic-768-normalized.hdf5), [scripts](benchmark/experiments/landmark_ann), [baseline logs](benchmark/results/landmark-ann-20261215)

| Index | Index size | B/vec | Build | R@10 | Batch QPS | Single query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IVFGraph` (`fp16`, `eff=1.0`) | 1,277 MiB | 1,761 | 21.8s | 98.17% | 46.0k | 0.15 ms |
| `IVFGraph` (`sq8`, `eff=0.85 / 1.0 / 2.0`) | 723 MiB | 997 | 20.6s | 97.12% / 97.70% / 98.85% | 78.3k / 74.1k / 56.7k | 0.06 / 0.06 / 0.07 ms |
| `IVFGraph` (`sq8, graph_k=0`, `eff=0.9 / 1.7`) | 670 MiB | 923 | 12.5s | 97.54% / 98.80% | 37.6k / 28.7k | 0.16 / 0.23 ms |
| `IVFGraph` (`tq-4b-cos`, `eff=1.0 / 2.0`) | 450 MiB | 620 | 29.7s | 97.10% / 98.11% | 48.2k / 39.4k | 0.12 / 0.14 ms |
| `IVFGraph` (`tq-3b-cos`, `eff=2.0`) | 380 MiB | 524 | 29.5s | 97.28% | 41.0k | 0.14 ms |
| `IVFGraph` (`tq-2b-cos`, `eff=1.0`) | 308 MiB | 425 | 28.5s | 94.32% | 52.6k | 0.12 ms |
| `TieredQIVF` `refine_path` (`1b→4b-cos`, `np=32`) | 295 MiB *(83 MiB in RAM w/ SSD)* | 406 | 43.5s | 98.40% | 5.4k | 0.93 ms |
| `TieredQIVF` `refine_path` (`1b→8b-cos`, `np=32`) | 573 MiB *(83 MiB in RAM w/ SSD)* | 790 | 57.3s | 99.39% | 5.6k | 0.84 ms |
| `TieredQIVF` (`3b-cos`, `np=64`) | 222 MiB | 305 | 27.2s | 96.08% | 1.4k | 2.32 ms |
| [FAISS](https://github.com/facebookresearch/faiss) `IVF1024,PQ96x4fs,Refine(SQ8)` (`np=32,kf=32` / `np=64,kf=64`) | 602 MiB | 829 | 33.0s | 97.8% / 98.7% | 12.7k / 7.9k | 0.40 / 0.62 ms |
| [PiPNN](https://github.com/ParAlg/PiPNN) (UINT8, `(degree, beam)=(48, 32) / (24, 48)`) | 753 MiB | 1,038 | 110.2s | 97.15% / 97.55% | 25.3k / 21.8k | 0.19 / 0.24 ms |
| [PiPNN](https://github.com/ParAlg/PiPNN) (FP32, `beam=32 / 48`) | 2,425 MiB | 3,342 | 112.2s | 98.03% / 99.17% | 12.2k / 9.0k | 0.22 / 0.27 ms |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) (autopilot, BF16 rerank, `leaves=32 / 48`) | 1,418 MiB | 1,955 | 560.1s | 97.13% / 98.02% | 10.8k / 9.3k | 0.77 / 0.86 ms |
| [ScaNN](https://github.com/google-research/google-research/tree/master/scann) (tuned AH + BF16 rerank, `leaves=16 / 24`) | 1,263 MiB | 1,740 | 56.9s | 97.23% / 98.13% | 15.9k / 10.4k | 0.42 / 0.54 ms |

The `IVFGraph` rows with a graph (except `fp16`) and the `refine_path` rows, whose file was in RAM, are from 2026-12-29; the others from 2026-12-15. Within that earlier session, at about 97.1% recall, `IVFGraph` SQ8 had 2.3× the batch QPS of PiPNN UINT8 and 3.6× that of tuned ScaNN, and built 6.1× and 3.1× faster.

PiPNN is upstream commit `443a328` (squared L2, fanout `10,3`, 1,024-point leaves, `alpha=1.13`, degree limit 64). Tuned ScaNN 1.4.2 is the fastest of seven configurations at equal recall (1,024 leaves, LUT16 hashing with 4 dims/block, BF16 reranking of 64 candidates); its INT8 reranking stops near 97.4% recall here.

On DBpedia-1536 (305k) and SIFT-1M, `IVFGraphIndex(final="sq8")` reaches 1.8–2.9× and 1.5–1.6× the throughput of FAISS `IVF1024,PQ{d/8}x4fs,Refine(SQ8)`, respectively.

## Python

### `IVFGraphIndex`

A two-level IVF in PCA space with a navigable graph on top. A search shortlists cells, picks starting rows from 2-bit sketches, walks the graph on compressed codes and reranks the best rows from the `final` store. `graph_k=0` skips the graph: builds are faster, searches slower. Routing uses L2, so normalize rows and queries for cosine similarity.

```python
from tieredq import IVFGraphIndex

index = IVFGraphIndex.build(vectors)      # final="sq8", the fastest

index = IVFGraphIndex.build(              # less RAM
    vectors,
    final="tieredq",
    final_code_bits=3 * vectors.shape[1],
    final_metric="cosine",
)
scores, ids = index.search(queries, k=10, effort=1.0)  # scores: -|q - x|^2
```

`effort` trades speed for recall. `index.search_params(effort)` shows the widths it sets, and each can be overridden.

Main build options:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `final` | `"sq8"` | Store for the last ranking: `"sq8"` (`d` bytes per row), `"fp16"` (`2d`) or `"tieredq"`. |
| `final_code_bits` | `None` | Bit budget for `final="tieredq"` (`None` → `2 * d`, max `8 * d`). |
| `final_metric` | `"l2"` | Metric of the TieredQ store. `"cosine"` and `"ip"` are for unit-normalized embeddings. |
| `graph_k` | `24` | Most graph links per row; `0` builds no graph. |
| `pca_dims` | `None` | PCA subspace width (`None` → `clamp(ceil64(d), 128, 256)`). |
| `coarse_lists` | `None` | Coarse IVF list count (`None` → power of two nearest `sqrt(N)`). |
| `projections` | `None` | Build projection cache: `"fp32"`, `"fp16"`, or `"stream"` (`None` picks `"stream"` when `d <= 2 * pca_dims`, else `"fp16"`). |

### `TieredQIVFIndex`

Compressed IVF. The number of lists, the local PCA models (`manifolds`) and, from 8,192 lists, a two-level router are chosen automatically.

```python
from tieredq import TieredQIVFIndex

# Lowest RAM: 1 bit per dimension in RAM, the rest in a file on SSD
index = TieredQIVFIndex(dimensions=d, code_bits=8 * d, metric="cosine", refine_path="refine.rows")
index.build(vectors)                                 # writes and attaches the file
index.attach_refine("refine.rows", reads="direct")   # optional: bypass the OS file cache
scores, ids = index.search(queries, k=10, nprobe=32)

# Everything in RAM
index = TieredQIVFIndex(dimensions=d, code_bits=4 * d, metric="cosine")
index.build(vectors)
```

- A search scans the leading bits of each code and refines the best `candidates=` rows with the rest. `scan_bits=` sets the split: by default 1 bit per dimension with `refine_path`, automatic in RAM.
- `TieredQPruning(confidence=8)`, passed as `pruning=`, skips rows early for faster, approximate scans.
- `build` also takes memory-mapped SQ8 data (`codes=`, `scales=`, `offsets=`) or a chunk `loader=`.
- `store_refine=False` leaves the refine rows to your own store: save `encode_refine(vectors)`, then call `candidates()` and `rescore()`.
- `attach_exact(...)` adds a last ranking stage on SQ8 vectors.

### `TieredQIndex`

```python
from tieredq import TieredQIndex

index = TieredQIndex(dimensions=d, code_bits=2 * d, metric="cosine")  # or "ip", "l2"
index.add(vectors)  # the first add trains the codec
scores, ids = index.search(queries, k=10)
```

`manifolds=0` picks 1 to 8 local PCA models by their gain on held-out rows. `scale_search_stride=4` builds faster for slightly lower recall. `set_query_decoder(...)`, also on `TieredQIVFIndex`, installs a query projection trained for ranking; it is not saved with the index.

### Ids, updates, filters and saving

All three indexes share these calls:

```python
index.add_with_ids(new_vectors, new_ids)   # any integers from 0 to 2^64 - 1; add(vectors) assigns the next free ones
index.remove(new_ids[:10])                 # one id or an array
index.contains(new_ids)                    # also: 42 in index

scores, ids = index.search(queries, k=10, allowlist=allowed_ids)   # a list, set or integer array; IVF also needs nprobe
allowed = index.prepare_filter(allowed_ids)                        # optional: faster when several searches share it
scores, ids = index.search(queries, k=10, allowlist=allowed)       # valid until the index changes

index.compact()                            # drop deleted rows, merge added ones
index.drift()                              # when to compact or rebuild

index.save("index.tq")
index = type(index).load("index.tq")       # also: to_bytes(), from_bytes(), pickle
```

- **Results:** a query returns `min(k, len(index))` rows, or `min(k, allowed ids)` with a filter. An unknown id in a filter raises `KeyError`.
- **`compact()`** needs no vectors and does not retrain, so scores stay the same.
- **`drift()`:** `pending_share` and `deleted_share` go back to 0 with `compact()`. A `distance_ratio` well above 1 means that added rows no longer fit the trained model: rebuild from the vectors.
- **`IVFGraphIndex`:** every search scores all rows added since the last `compact()`, so compact once they are more than a few percent. On 200k Landmark rows, 1% added cost 1.7x the latency and 10% about 20x. Rebuild when `clipped_rows` grows: those `sq8` rows lie outside the trained value range.
- **`refine_path`:** `compact()` writes a new file next to the old one (`refine.1.rows`). The last saved index still needs the old file, so call `save()` before deleting it. A file of another index or build is rejected.
- **Filters on `TieredQIVFIndex`:** a filtered search scans more than `nprobe` lists where needed, to keep about the recall of an unfiltered one. The fewer rows are allowed, the slower it gets, up to about 3x.
- **Old files:** those of the former `TieredQNestedIVFIndex` must be rebuilt.

## Rust

The repository includes [Rust codec bindings](bindings/rust/README.md) for training, encoding, reconstruction, and inner-product scoring on Linux.

## C++

Requires CMake 3.18+ and a C++20 compiler (GCC or Clang; `ftlc` works on x86-64 Linux). There are no BLAS, LAPACK or OpenMP dependencies. On Linux, `liburing` is optional and speeds up reads from SSD.

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix /desired/prefix
```

Link `TieredQ::TieredQ` via `find_package(TieredQ CONFIG REQUIRED)` or `FetchContent`. Headers live under `<tieredq/...>`:

- `<tieredq/ivf_graph.h>` — `tq::IVFGraphIndex` (`IVFGraphFinal::sq8`, `fp16`, `tieredq`)
- `<tieredq/tieredq.h>` — `tq::TieredQ`, `tq::TieredQIndex`, `tq::TieredQIVFIndex`
- `<tieredq/tieredq_list_blocks.h>` — `tq::TieredQListBlocks`: scan rows in list memory you own (see below)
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

### Codes in your own inverted lists

`TieredQListBlocks` gives databases the fast scan kernels over memory they own, such as heap lists, read-only mappings or disk pages, without copying. The caller keeps ids, deletes, filters and top-k. The block layout is versioned and the same on every CPU.

```cpp
#include <tieredq/tieredq_list_blocks.h>

tq::TieredQListBlocks lists(codec);                     // codec: a trained tq::TieredQ
const size_t capacity = lists.round_capacity(rows);     // multiples of 16
std::vector<uint8_t> block(lists.block_bytes(capacity));
std::vector<uint8_t> fine(rows * lists.fine_bytes() + lists.fine_read_slack);
for (size_t i = 0; i < rows; ++i)                       // append or overwrite single slots
  lists.write_row(block.data(), fine.data(), capacity, i, codes + i * codec.bytes_per_vector());

tq::TieredQListBlocks::Scanner scanner(lists);          // one per thread
scanner.set_query(query);
scanner.score(block.data(), capacity, rows, scores);    // larger is better, for every metric
if (lists.fine_bytes()) scanner.rescore(fine.data(), candidates, count, scores);
```

Codes too wide for the kernels are split into a scanned prefix and a fine row that rescores the best `candidate_depth(k, rows)` candidates. Passing `prefix_bits` splits any code, so that the fine rows can stay on disk. Train the codec with the same `TieredQConfig::prefix_bits`: tiers and codebooks then follow the prefix, which scans almost as accurately as a codec of its size.

## Benchmarks

See the [latest results against RaBitQ and Qdrant TQ+](benchmark/results/matched-recall-20261227/README.md) and [benchmark/README.md](benchmark/README.md) for the benchmark tools.

---

Disclaimer: everything but the core idea (TieredQ) was created using coding agents (Neon, Opus, GPT et al).
