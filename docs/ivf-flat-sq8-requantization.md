# IVF-Flat cosine with supplied SQ8 codes

The previous cosine build decoded, normalized and re-encoded supplied codes
with a new per-column codec. The public header documented this behavior.
Even small changes in column extrema can move the grid for every row.

IVF-Flat retains the supplied codes and codec for SQ8 storage. Training and
assignment use normalized decoded rows. At build time the index stores the
inverse length of each decoded row in the existing per-row score buffer.
A zero row has multiplier zero. List scans multiply each dot product by
that factor, and graph queries are normalized for routing. Applying the
factor after the dot product can change FP32 rounding near ties.

This applies to supplied SQ8 codes in cosine IVF-Flat. Float input is
normalized and quantized once. Nested IVF scores the supplied SQ8
refinement rows directly using its configured metric. IVFGraph trains
its own SQ8 or FP16 final store and scores it with squared L2.

## DBpedia measurements

[The benchmark](../benchmark/measure.py) already computes set recall@10.
Positional agreement counts matching IDs at the same rank and is included
only to show how often the order changes within the top ten.

I cast the FP16 base to FP32, normalized each row and used per-column
min/max to quantize it to signed bytes. Both builds received identical
codes, scales and offsets. I used all 305,696 rows,
2,000 queries, k=10, six OpenMP threads and one OpenBLAS thread. I warmed
each build with 64 queries and timed three complete search calls per
configuration, excluding construction and recall evaluation. Exhaustive
search uses a single list. For partial probing I supplied the same 256
randomly sampled centroids (NumPy seed 42) and probed 16 lists.

| Probes | Supplied codes, cosine | Set recall@10 | Positional agreement | Seconds per 2,000 queries (median) |
| --- | --- | ---: | ---: | ---: |
| 1/1 | Re-encode | 0.97405 | 0.78035 | 12.76 |
| 1/1 | Preserve codes | 0.99460 | 0.95045 | 12.94 |
| 16/256 | Re-encode | 0.89055 | 0.58975 | 8.10 |
| 16/256 | Preserve codes | 0.90095 | 0.68445 | 8.02 |

Preserving codes recovered 411 of 20,000 top-ten hits on balance with
exhaustive search and 208 with partial probing. Timings on this shared
host vary between runs.
