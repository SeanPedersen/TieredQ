"""Recall@10 versus index size: `plot_recall_size.py RESULTS CURVES` writes RESULTS/recall-storage.png and .pdf.

RaBitQ and TQ+ come from RESULTS/*/memory.csv (one seed), TieredQ from the three-seed means in CURVES, the points.csv of
the recall_storage experiment.
"""
from collections import defaultdict
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recall_storage"))
from plot import PANELS, draw


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def chart_points(results, curves):
    """{(dataset, codec): [(bits per dimension, recall, recall std)]}, ascending by size."""
    points = defaultdict(list)
    for row in read(curves):
        if row["codec"] == "tieredq":
            points[row["dataset"], "tieredq"].append(
                (float(row["index_bits_per_dim"]), float(row["recall10_mean"]), float(row["recall10_std"])))
    for dataset in PANELS:
        for row in read(results / dataset / "memory.csv"):
            if row["codec"] != "tieredq":
                size = float(row["disk_bits_per_vector"]) / int(row["d"])
                points[dataset, row["codec"]].append((size, float(row["recall10"]), 0.0))
    return {key: sorted(value) for key, value in points.items()}


if __name__ == "__main__":
    results = Path(sys.argv[1])
    draw(chart_points(results, Path(sys.argv[2])), results)
