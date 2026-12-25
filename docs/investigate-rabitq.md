# RaBitQ on DBpedia OpenAI 1536

The original set recall@10 figures were 0.0784, 0.0866 and 0.0875 at
1, 2 and 3 bits. The report omitted the implementation, seed and preprocessing.

I tested benchmark/build-adapters/codec_native with BENCH_SEED=0, the
flat RaBitQ adapter in IP mode, and the first 100 dbp_q.f32 queries.
I cast dbp_base.npy to FP32 and normalized each row. Full-base truth
came from dbp_gt.npy. The original adapter used the pinned RaBitQ-Library commit
`ced3763857e7e4e48553951bf66fabc8517bc4f0` with the seeded rotation overlay.

## AVX2 sign-bit accumulation

The high-accuracy kernel splits each 16-bit lookup into two bytes. At
1024 dimensions, AVX2 combines two lanes of 128 lookup sums in 16 bits
and widens the result as signed. A byte sum can reach 256 × 255 = 65,280.
The sign change at 32,768 corrupts the first-bit inner product used by
every width. Upstream [fixed the widening](https://github.com/VectorDB-NTU/RaBitQ-Library/commit/7e39df2fcff6161af5c4a77cc3dd1709684fb52b) after the pinned revision by using unsigned extension.
During diagnosis, limiting AVX2 to 512 dimensions per chunk capped the
sum at 32,640. The current benchmark uses the upstream fix directly.
The earlier [OpenAI3-1536 benchmark](tieredq-vs-rabitq-benchmark.md)
used the same revision on an [AVX-512 host](../benchmark/results/issue4-range-refresh-20261027/reuse/issue4-meta.json)
with native compilation.

| Full base, first 100 queries, set recall@10 | 2 bits | 3 bits |
| --- | ---: | ---: |
| Original AVX2, native pruning | 0.118 | 0.121 |
| Original AVX2, BENCH_FULL_SCORE=ON | 0.118 | 0.121 |
| Corrected AVX2, native pruning | 0.900 | 0.943 |

Disabling pruning changed some IDs but left aggregate recall unchanged.
For a separate check on the first 8192 rows and 100 queries, I regenerated
unpacked codes with the native encoder and scored them by scalar dot product
using the same rotation, center and factors. The first-bit dot product's
root mean square error fell from 58.65 to 0.000044. Extra-bit dot products
already agreed within 0.0000004 RMS. With full scoring, top-ten set overlap
with the scalar reference went from 214/1000 to 1000/1000 at two bits and
from 208/1000 to 1000/1000 at three bits.

## Upstream verification

The benchmark now pins [`d0fc40162632`](https://github.com/VectorDB-NTU/RaBitQ-Library/commit/d0fc40162632e77ef9c28539f1b762f9103db246).
The default build uses unmodified upstream sources and passes seed 0
through the native rotation API for this run. On the same full base
and first 100 queries, native pruning produced set recall@10 of **0.829,
0.908 and 0.943** at 1, 2 and 3 bits respectively. The release also
changed rotation and encoding code, so these results measure the whole
upgrade. The 512-dimensional workaround was only used for the diagnostic
comparison above.
