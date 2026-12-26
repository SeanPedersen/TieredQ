# Recall@10 versus index size, 2026-12-26

![Recall versus index size](recall-storage.png)

- **TieredQ:** library `390131b`, default flat fast index (fine tiers, automatic manifolds), native L2 on SIFT, cosine elsewhere. All six datasets are new measurements.
- **RaBitQ and Qdrant TQ+:** new on Landmark (RaBitQ `d0fc401`, Qdrant `222b2e4`). The other five panels reuse the [2026-11-05 run](../issue4-current-20261105/README.md), which used RaBitQ `ced3763`. `points.csv` names the source of every plotted point.
- **Protocol:** 1,000 queries, seeds 0–2, exhaustive compressed top-10 search of the saved and reloaded index. Size is the complete saved index over the base rows. Error bars are the standard deviation over seeds; the dotted line marks 0.95 recall.
- **Inputs:** base rows and queries match the November hashes (`experiments/recall_storage/expected_inputs.json`). Landmark's recomputed truth agrees with the neighbors in the VIBE file.
- **Reference check:** on Gemini, seed 0, TQ+ reproduced its November recall exactly and the newer RaBitQ gave 0.7192 / 0.8579 / 0.9526 against November means of 0.7216 / 0.8549 / 0.9516. These rows are in `gemini/cells.csv` and are not plotted.
- **Hosts:** 2-vCPU Google Colab VMs of differing CPU models (`*/host-*.json`). `build_s` was recorded on shared VMs and is not a timing benchmark. Query speed and RAM were not measured.

[`comparison.md`](comparison.md) compares the codecs, and TieredQ with its November curve, at equal size. A dash means the size lies outside the TieredQ range measured in that run. TieredQ values are linear interpolations; where November's budgets are sparse they understate its curve.

Against November, TieredQ gained clearly on SIFT and at small sizes on GloVe. On Gemini, OpenAI and MS MARCO it stayed within about one point.

## Reproduction

```sh
bash benchmark/experiments/recall_storage/vm_setup.sh qdrant   # fresh Ubuntu VM; "qdrant" only for TQ+
cd benchmark
PYTHONPATH=build-adapters .venv/bin/python experiments/recall_storage/measure_cells.py sift --data data --output OUT/sift
.venv/bin/python experiments/recall_storage/plot.py OUT
```

Landmark used `--codecs rabitq qdrant tieredq`. The runner resumes from an existing `cells.csv`.
