# RAM, speed and build cost at matched recall, 2026-12-27

One TieredQ index per RaBitQ and Qdrant TQ+ configuration (1, 2 and 4 bits per dimension), at the bit budget that gives the same recall@10. Six datasets, 36 comparisons.

| Quantity | All | RaBitQ | Qdrant TQ+ |
| --- | ---: | ---: | ---: |
| Index RAM saved | 42% (8% to 64%) | 42% (25% to 64%) | 42% (8% to 63%) |
| Process RAM saved | 41% (8% to 62%) | 42% (24% to 62%) | 40% (8% to 62%) |
| Disk saved | 42% (8% to 66%) | 42% (25% to 66%) | 42% (8% to 64%) |
| QPS ratio, 1 thread, single queries | 1.15× (0.20 to 13.48), better in 22/36 | 0.62× (0.20 to 1.50), better in 4/18 | 2.07× (1.02 to 13.48), better in 18/18 |
| QPS ratio, 8 threads, batch 32 | 1.60× (0.25 to 8.29), better in 26/36 | 0.97× (0.25 to 2.04), better in 9/18 | 2.62× (0.82 to 8.29), better in 17/18 |
| Build time ratio | 1.40× (0.50 to 60.85), better in 13/36 | 2.27× (0.98 to 60.85), better in 1/18 | 0.73× (0.50 to 2.91), better in 12/18 |
| Build peak RAM ratio | 0.99× (0.35 to 11.41), better in 18/36 | 1.16× (0.65 to 11.41), better in 7/18 | 0.63× (0.35 to 6.20), better in 11/18 |

Medians, with the range in parentheses. Ratios are TieredQ over the reference.

Index RAM saved at the reference's 1 / 2 / 4 bits:

| Dataset | vs RaBitQ | vs Qdrant TQ+ |
| --- | ---: | ---: |
| SIFT1M | 63 / 64 / 50% | 63 / 54 / 45% |
| Landmark-Nomic-768 | 57 / 60 / 48% | 63 / 61 / 47% |
| MS MARCO (Cohere) | 41 / 46 / 43% | 41 / 44 / 38% |
| OpenAI-1536 | 38 / 42 / 37% | 43 / 41 / 31% |
| Gemini-768 | 35 / 41 / 37% | 38 / 43 / 35% |
| GloVe-200 | 34 / 32 / 25% | 23 / 15 / 8% |

## Recall versus index size

![Recall@10 versus index size](recall-storage.png)

TieredQ points are three-seed means from the [2026-12-26 run](../recall-storage-20261226/README.md) (library `390131b`); RaBitQ and TQ+ are this run's seed 0.

## Every comparison

Reference → TieredQ.

| Dataset | Reference | TieredQ bits/dim | Recall@10 (%) | Index RAM (MB) | Saved | Disk (MB) | QPS 1t | QPS 8t, b32 | Build (s) | Build peak (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT1M | RaBitQ 1-bit | 0.38 | 24.3 → 25.1 | 28.0 → 10.4 | 63% | 28.0 → 10.1 | 294 → 441 | 934 → 1,662 | 0.1 → 1.3 | 29 → 72 |
| SIFT1M | Qdrant TQ+ 1-bit | 0.38 | 26.9 → 25.1 | 28.0 → 10.4 | 63% | 28.0 → 10.1 | 33 → 441 | 201 → 1,662 | 1.6 → 1.3 | 57 → 72 |
| SIFT1M | RaBitQ 2-bit | 0.81 | 55.2 → 55.3 | 52.0 → 18.7 | 64% | 52.0 → 17.8 | 213 → 246 | 721 → 1,127 | 1.0 → 1.3 | 53 → 68 |
| SIFT1M | Qdrant TQ+ 2-bit | 0.88 | 56.1 → 57.1 | 44.0 → 20.1 | 54% | 44.0 → 19.1 | 90 → 218 | 417 → 927 | 2.1 → 1.5 | 89 → 74 |
| SIFT1M | RaBitQ 4-bit | 2.25 | 85.3 → 85.2 | 84.0 → 42.0 | 50% | 84.0 → 41.0 | 185 → 133 | 924 → 714 | 0.9 → 1.7 | 85 → 83 |
| SIFT1M | Qdrant TQ+ 4-bit | 2.25 | 85.3 → 85.2 | 76.0 → 42.0 | 45% | 76.0 → 41.0 | 83 → 133 | 402 → 714 | 3.2 → 1.7 | 153 → 83 |
| Landmark-Nomic-768 | RaBitQ 1-bit | 0.42 | 74.4 → 74.5 | 82.2 → 35.5 | 57% | 82.2 → 35.3 | 130 → 149 | 579 → 1,181 | 0.6 → 4.1 | 84 → 308 |
| Landmark-Nomic-768 | Qdrant TQ+ 1-bit | 0.33 | 69.6 → 69.6 | 79.1 → 29.3 | 63% | 79.1 → 29.2 | 42 → 199 | 173 → 1,348 | 6.6 → 4.1 | 161 → 308 |
| Landmark-Nomic-768 | RaBitQ 2-bit | 0.79 | 85.9 → 85.6 | 161.3 → 64.0 | 60% | 161.3 → 63.6 | 134 → 79 | 644 → 346 | 4.1 → 5.9 | 163 → 310 |
| Landmark-Nomic-768 | Qdrant TQ+ 2-bit | 0.73 | 84.1 → 84.0 | 152.2 → 59.3 | 61% | 152.2 → 59.0 | 45 → 85 | 207 → 210 | 9.4 → 4.8 | 307 → 308 |
| Landmark-Nomic-768 | RaBitQ 4-bit | 2.06 | 95.2 → 95.1 | 307.4 → 158.7 | 48% | 307.4 → 158.2 | 130 → 53 | 621 → 152 | 5.3 → 7.7 | 309 → 318 |
| Landmark-Nomic-768 | Qdrant TQ+ 4-bit | 2.06 | 95.2 → 95.1 | 298.2 → 158.7 | 47% | 298.2 → 158.2 | 34 → 53 | 185 → 152 | 13.8 → 7.7 | 599 → 318 |
| MS MARCO (Cohere) | RaBitQ 1-bit | 0.60 | 76.4 → 76.3 | 140.0 → 82.0 | 41% | 140.0 → 81.9 | 75 → 57 | 347 → 556 | 1.0 → 9.0 | 142 → 185 |
| MS MARCO (Cohere) | Qdrant TQ+ 1-bit | 0.59 | 75.5 → 75.6 | 136.0 → 79.9 | 41% | 136.0 → 79.9 | 27 → 58 | 124 → 524 | 12.0 → 9.3 | 291 → 186 |
| MS MARCO (Cohere) | RaBitQ 2-bit | 1.12 | 87.3 → 87.4 | 276.0 → 148.3 | 46% | 276.0 → 148.1 | 76 → 29 | 373 → 324 | 7.6 → 11.1 | 278 → 196 |
| MS MARCO (Cohere) | Qdrant TQ+ 2-bit | 1.11 | 87.2 → 87.2 | 264.0 → 147.2 | 44% | 264.0 → 147.1 | 27 → 29 | 121 → 315 | 16.6 → 10.8 | 546 → 194 |
| MS MARCO (Cohere) | RaBitQ 4-bit | 2.30 | 95.7 → 95.7 | 532.0 → 303.7 | 43% | 532.0 → 303.5 | 77 → 27 | 247 → 263 | 10.5 → 14.4 | 534 → 350 |
| MS MARCO (Cohere) | Qdrant TQ+ 4-bit | 2.46 | 96.2 → 96.2 | 520.0 → 323.7 | 38% | 520.0 → 323.5 | 21 → 24 | 111 → 233 | 23.6 → 14.9 | 1,058 → 370 |
| OpenAI-1536 | RaBitQ 1-bit | 0.61 | 83.4 → 83.5 | 203.8 → 126.0 | 38% | 203.8 → 125.8 | 52 → 35 | 243 → 388 | 1.4 → 20.7 | 206 → 562 |
| OpenAI-1536 | Qdrant TQ+ 1-bit | 0.55 | 82.7 → 82.4 | 199.9 → 114.9 | 43% | 199.8 → 114.7 | 18 → 40 | 80 → 432 | 17.7 → 19.6 | 404 → 560 |
| OpenAI-1536 | RaBitQ 2-bit | 1.18 | 91.0 → 90.9 | 403.6 → 233.0 | 42% | 403.6 → 232.9 | 53 → 20 | 247 → 217 | 11.1 → 26.5 | 406 → 364 |
| OpenAI-1536 | Qdrant TQ+ 2-bit | 1.18 | 91.0 → 90.9 | 391.7 → 233.0 | 41% | 391.6 → 232.9 | 19 → 20 | 90 → 217 | 25.2 → 26.5 | 787 → 364 |
| OpenAI-1536 | RaBitQ 4-bit | 2.53 | 96.8 → 97.0 | 787.2 → 496.4 | 37% | 787.2 → 496.2 | 52 → 21 | 248 → 190 | 17.7 → 38.4 | 790 → 580 |
| OpenAI-1536 | Qdrant TQ+ 4-bit | 2.72 | 97.2 → 97.2 | 775.3 → 534.6 | 31% | 775.3 → 534.4 | 16 → 20 | 77 → 179 | 35.9 → 31.6 | 1,554 → 620 |
| Gemini-768 | RaBitQ 1-bit | 0.56 | 71.9 → 72.1 | 10.7 → 6.9 | 35% | 10.7 → 6.9 | 1,199 → 1,673 | 5,001 → 6,840 | 0.1 → 5.3 | 12 → 141 |
| Gemini-768 | Qdrant TQ+ 1-bit | 0.50 | 69.8 → 69.6 | 10.3 → 6.4 | 38% | 10.3 → 6.4 | 338 → 1,780 | 1,432 → 7,634 | 0.9 → 2.6 | 23 → 141 |
| Gemini-768 | RaBitQ 2-bit | 1.12 | 85.8 → 85.8 | 21.0 → 12.4 | 41% | 21.0 → 12.4 | 1,165 → 755 | 2,759 → 1,735 | 0.5 → 2.3 | 23 → 141 |
| Gemini-768 | Qdrant TQ+ 2-bit | 1.01 | 84.0 → 84.1 | 19.8 → 11.3 | 43% | 19.8 → 11.2 | 337 → 951 | 1,467 → 4,438 | 1.3 → 2.0 | 42 → 141 |
| Gemini-768 | RaBitQ 4-bit | 2.41 | 95.3 → 95.5 | 40.0 → 25.3 | 37% | 40.0 → 25.2 | 1,151 → 233 | 4,466 → 1,973 | 0.8 → 2.3 | 42 → 141 |
| Gemini-768 | Qdrant TQ+ 4-bit | 2.40 | 95.2 → 95.3 | 38.8 → 25.1 | 35% | 38.8 → 25.0 | 255 → 277 | 1,330 → 1,731 | 1.8 → 3.0 | 80 → 141 |
| GloVe-200 | RaBitQ 1-bit | 0.92 | 38.1 → 37.3 | 40.0 → 26.3 | 34% | 40.0 → 26.3 | 230 → 167 | 1,071 → 1,257 | 0.2 → 1.7 | 41 → 42 |
| GloVe-200 | Qdrant TQ+ 1-bit | 0.88 | 35.6 → 36.1 | 33.0 → 25.3 | 23% | 33.0 → 25.3 | 31 → 165 | 193 → 1,300 | 2.3 → 2.5 | 67 → 41 |
| GloVe-200 | RaBitQ 2-bit | 1.92 | 64.3 → 64.4 | 76.0 → 51.3 | 32% | 76.0 → 51.3 | 188 → 104 | 605 → 789 | 1.7 → 1.6 | 77 → 67 |
| GloVe-200 | Qdrant TQ+ 2-bit | 1.84 | 62.3 → 62.2 | 58.0 → 49.3 | 15% | 58.0 → 49.3 | 37 → 108 | 225 → 826 | 3.3 → 1.6 | 117 → 66 |
| GloVe-200 | RaBitQ 4-bit | 3.76 | 88.2 → 88.2 | 132.0 → 99.3 | 25% | 132.0 → 99.3 | 168 → 78 | 793 → 648 | 1.6 → 2.6 | 133 → 118 |
| GloVe-200 | Qdrant TQ+ 4-bit | 3.76 | 88.2 → 88.2 | 108.0 → 99.3 | 8% | 108.0 → 99.3 | 40 → 78 | 246 → 648 | 5.2 → 2.6 | 217 → 118 |

## Method

- **Libraries:** TieredQ `66274fe` with its default flat fast index, RaBitQ `d0fc401`, Qdrant `222b2e4`. All results use seed 0.
- **Matching:** the starting budget comes from the [2026-12-26 recall curves](../recall-storage-20261226/README.md) and is corrected with measured indexes, at most six per reference. 31 of 36 pairs are within 0.3 points. The others are SIFT against RaBitQ 1-bit (+0.8), TQ+ 1-bit (−1.7) and TQ+ 2-bit (+1.0), and GloVe against RaBitQ 1-bit (−0.9) and TQ+ 1-bit (+0.6). Codes are whole bytes, so on low-dimensional data one step moves recall by a point or more.
- **Recall:** 1,000 queries against exact FP32 neighbors, exhaustive search of the saved and reloaded index.
- **RAM:** index RAM is the loaded index's own accounting; process RAM is the growth in resident memory after loading. Build peak is the growth over the loaded FP32 vectors.
- **Speed:** median of three interleaved rounds over 256 queries, for single queries on one thread and batches of 32 on eight threads.
- **Build:** one fresh process per index with eight threads, covering training, encoding and packing. TieredQ's first Gemini build (5.3 s) was slower than its later ones (2.0 to 3.0 s).
- **Host:** Google Colab VM, AMD EPYC 7B12, 4 cores / 8 threads, AVX2, no AVX-512 ([`host-lscpu.txt`](host-lscpu.txt)). The VM is shared: some configurations varied by more than 2× between rounds, so treat single speed ratios as approximate.

`comparison.csv` holds the table above in full precision; each dataset directory holds the raw `matched.csv`, `memory.csv` and `speed.csv`. `memory.csv` also lists the budgets tried while matching.

## Reproduction

```sh
bash benchmark/experiments/recall_storage/vm_setup.sh qdrant   # fresh Ubuntu VM
cd benchmark
for phase in references match speed; do
  PYTHONPATH=build-adapters .venv/bin/python experiments/matched_recall/measure_matched.py $phase sift \
    --curves results/recall-storage-20261226/points.csv --data data --output OUT/sift
done
.venv/bin/python experiments/matched_recall/report.py OUT   # needs all six datasets
.venv/bin/python experiments/matched_recall/plot_recall_size.py OUT results/recall-storage-20261226/points.csv
```
