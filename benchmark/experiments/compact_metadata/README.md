# Compact TieredQ rows

This experiment uses a shared TieredQ model with 256 centroids. It quantizes the row factor and centroid correction from binary16 to 7 bits each using a separate affine range per centroid. The compact store keeps the original row order and centroid bytes. A lossless rANS stream per 1,024-row tile compresses the PCA codes, with a distribution shared by ranks of the same bit width. The compact model spends the saved bytes on a higher TieredQ code budget.

The scorer expands one tile per worker and reuses it across the query batch. It scores every row with the TieredQ kernels. The RAM accounting includes the reloaded codec, actual packed metadata and rANS streams, entropy tables, and tile offsets. It excludes training buffers, original vectors, and transient query and tile scratch. Throughput and process RSS need separate measurements.

## Run

Build and run from the repository root.

```sh
cmake -S benchmark/experiments/compact_metadata -B build/compact-metadata -DCMAKE_BUILD_TYPE=Release
cmake --build build/compact-metadata --target compact_metadata -j 8
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmark/experiments/compact_metadata/run.py \
  --library build/compact-metadata/libcompact_metadata.so --output /tmp/compact-nomic.npz \
  --dataset landmark --rows 300000 --seed 43 --bits 832
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python benchmark/experiments/compact_metadata/verify.py \
  --library build/compact-metadata/libcompact_metadata.so
```

Use `--ann-data` and `--projection-data` to point to different cache roots. Landmark, GloVe, and SIFT use the existing benchmark queries. DBpedia-512 and the CLIP cache use queries held out from the base. Both arms use the same training rows and query vectors, 256 centroids, the full codec with fine tiers disabled, and exhaustive Recall@10. SIFT uses L2 and the embeddings use cosine. The script chooses the compact budget from measured bytes alone, reports the paired query interval, and saves each query's recall for both arms. Use `--raw` to test 7-bit metadata with the original PCA payload layout or `--queries` to enlarge the query set while holding the trained codec fixed.

## Measured comparisons

| Dataset | Rows | Seed | Vanilla / compact code bits | Vanilla / compact B per row | Vanilla / compact Recall@10 |
|---|---:|---:|---:|---:|---:|
| SIFT-128 | 200,000 | 43 | 128 / 144 | 23.18 / 22.30 | 58.50% / 62.65% |
| SIFT-128 | 200,000 | 43 | 256 / 280 | 39.23 / 38.64 | 79.98% / 82.20% |
| GloVe-100 | 200,000 | 42 | 112 / 128 | 19.65 / 19.11 | 39.80% / 43.85% |
| GloVe-100 | 200,000 | 42 | 208 / 232 | 31.66 / 31.04 | 65.88% / 69.60% |
| Landmark–Nomic-768 | 300,000 | 43 | 832 / 888 | 113.55 / 113.47 | 90.00% / 90.33% |
| DBpedia-512 | 80,000 | 42 | 1032 / 1096 | 146.56 / 146.08 | 91.00% / 91.28% |
| DBpedia-512 | 80,000 | 43 | 1032 / 1096 | 146.56 / 146.10 | 91.55% / 91.80% |
| CLIP-512 cache | 80,000 | 42 | 1032 / 1104 | 145.12 / 145.08 | 93.60% / 94.45% |
| CLIP-512 cache | 80,000 | 43 | 1032 / 1104 | 145.12 / 144.89 | 94.10% / 94.88% |

Each row uses 400 queries, or 300 for Landmark. The paired query intervals for Nomic and DBpedia include zero at these sample sizes. The larger DBpedia run with 1,600 queries measured 90.99% versus 91.57% Recall@10 at 146.56 versus 146.08 B per row, a gain of 0.58 percentage points with a paired 95% interval of +0.18 to +0.97 points.

[Follow-up measurements and ablations](https://github.com/SeanPedersen/TieredQ/issues/77)
