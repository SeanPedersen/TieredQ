"""Recall@10 versus saved index size: fresh TieredQ cells plus the 2026-11-05 run's RaBitQ and TQ+ cells.

`plot.py RUN_DIR` reads RUN_DIR/*/cells.csv and writes points.csv (every plotted mean with its source),
comparison.md (against November and against both references at equal storage) and recall-storage.png/.pdf.
"""
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NOVEMBER = Path(__file__).resolve().parents[2] / "results/issue4-current-20261105"
PANELS = {"sift": "SIFT 1M · 128d", "glove1m": "GloVe 1M · 200d", "landmark": "Landmark-Nomic 760K · 768d",
          "gemini": "DBpedia-Gemini 99K · 768d", "openai1m": "DBpedia-OpenAI 1M · 1536d",
          "msmarco1m": "MS MARCO-Cohere 1M · 1024d"}
CODECS = {"tieredq": ("TieredQ", "#1f77b4", "o"), "rabitq": ("RaBitQ", "#d95f02", "s"),
          "qdrant": ("Qdrant TQ+", "#1b9e77", "D")}
SEEDS = {0, 1, 2}
RECALL_TARGET = 0.95
INK, MUTED = "#222222", "#666666"


def fresh_rows(run):
    rows = {}
    for path in sorted(run.glob("*/cells.csv")):
        for row in csv.DictReader(path.open()):
            # The pilot's Gemini reference cells only check the setup; the panel keeps the November references.
            if row["codec"] != "tieredq" and row["dataset"] != "landmark":
                continue
            rows[row["dataset"], row["codec"], float(row["bits"]), int(row["seed"])] = row
    return [(*key, float(row["disk_bits_per_vector"]) / int(row["d"]), float(row["recall10"]), run.name)
            for key, row in rows.items()]


def november_rows(codecs):
    rows = {}
    for folder in (NOVEMBER, NOVEMBER / "glove1m"):
        for path in folder.glob("match-b*/cells.csv"):
            for row in csv.DictReader(path.open()):
                if row["dataset"] in PANELS and row["codec"] in codecs:
                    budget = int(row["requested_code_bits"] or 0) or int(row["target_bits"])
                    rows[row["dataset"], row["codec"], budget, int(row["seed"])] = (
                        float(row["disk_bits_per_vector"]) / int(row["d"]), float(row["recall10"]))
    return [(*key, *value, NOVEMBER.name) for key, value in rows.items()]


def mean_points(rows):
    """{(dataset, codec): [(storage, recall, recall std, bits, source)]} over budgets measured at every seed."""
    cells = defaultdict(dict)
    for dataset, codec, bits, seed, storage, recall, source in rows:
        cells[dataset, codec, bits, source][seed] = (storage, recall)
    points = defaultdict(list)
    for (dataset, codec, bits, source), by_seed in cells.items():
        if set(by_seed) != SEEDS:
            continue
        storage, recall = zip(*by_seed.values())
        points[dataset, codec].append((max(storage), statistics.mean(recall), statistics.stdev(recall), bits, source))
    return {key: sorted(value) for key, value in points.items()}


def recall_at(points, storage):
    """Recall interpolated along the curve; None outside its measured range."""
    x, y = [p[0] for p in points], [p[1] for p in points]
    return float(np.interp(storage, x, y)) if x[0] <= storage <= x[-1] else None


def draw(points, output):
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#bbbbbb", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.4), layout="constrained")
    for axis, (dataset, title) in zip(axes.flat, PANELS.items()):
        for codec, (label, color, marker) in CODECS.items():
            curve = points.get((dataset, codec), [])
            if curve:
                storage, recall, deviation, *_ = zip(*curve)
                axis.errorbar(storage, recall, yerr=deviation, color=color, marker=marker, markersize=6.5, linewidth=2,
                              elinewidth=1.2, markeredgecolor="white", markeredgewidth=0.8, label=label,
                              zorder=3 if codec == "tieredq" else 2)
        axis.axhline(RECALL_TARGET, color=MUTED, linestyle=(0, (2, 3)), linewidth=1, zorder=1)
        axis.set_title(title, fontsize=13.5, fontweight="bold", loc="left")
        axis.set_xlim(left=0)
        axis.grid(alpha=0.25, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Recall@10")
    for axis in axes[-1]:
        axis.set_xlabel("Index size (bits per original dimension)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=len(CODECS), frameon=False, fontsize=13.5)
    figure.savefig(output / "recall-storage.png", dpi=180, facecolor="white")
    figure.savefig(output / "recall-storage.pdf")


def comparison(points, november):
    lines = ["# Recall@10 at equal index size", "", "Means over seeds 0–2; TieredQ is interpolated between measured budgets.",
             "", "| Dataset | Size (b/dim) | Reference | Reference recall | TieredQ | Δ points | TieredQ, November |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for dataset, title in PANELS.items():
        for codec in ("rabitq", "qdrant"):
            for storage, recall, *_ in points.get((dataset, codec), []):
                now = recall_at(points.get((dataset, "tieredq"), [(np.inf, 0)]), storage)
                before = recall_at(november[dataset, "tieredq"], storage) if (dataset, "tieredq") in november else None
                show = lambda value: "–" if value is None else f"{value:.4f}"
                delta = "–" if now is None else f"{100 * (now - recall):+.2f}"
                lines.append(f"| {title} | {storage:.2f} | {CODECS[codec][0]} | {recall:.4f} | {show(now)} | {delta} | {show(before)} |")
    return "\n".join(lines) + "\n"


def main():
    run = Path(sys.argv[1]).resolve()
    points = mean_points(fresh_rows(run) + november_rows({"rabitq", "qdrant"}))
    november = mean_points(november_rows({"tieredq"}))
    with (run / "points.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "codec", "requested_bits", "index_bits_per_dim", "recall10_mean", "recall10_std", "source"])
        for (dataset, codec), curve in points.items():
            writer.writerows([dataset, codec, bits, f"{storage:.4f}", f"{recall:.4f}", f"{deviation:.4f}", source]
                             for storage, recall, deviation, bits, source in curve)
    (run / "comparison.md").write_text(comparison(points, november))
    draw(points, run)


if __name__ == "__main__":
    main()
