"""Tables of a matched-recall run: `report.py RESULTS` writes RESULTS/comparison.csv and prints Markdown.

RESULTS holds one directory per dataset with matched.csv, memory.csv and speed.csv from measure_matched.py. RAM is the
loaded index (component accounting); speed is the median of the rounds.
"""
import csv
from pathlib import Path
from statistics import median
import sys

DATASETS = {"sift": ("SIFT1M", 128), "landmark": ("Landmark-Nomic-768", 768), "msmarco1m": ("MS MARCO (Cohere)", 1024),
            "openai1m": ("OpenAI-1536", 1536), "gemini": ("Gemini-768", 768), "glove1m": ("GloVe-200", 200)}
REFERENCES = {"rabitq": "RaBitQ", "qdrant": "Qdrant TQ+"}
SPEEDS = {"qps_1t": ("1", "1"), "qps_8t_b32": ("8", "32")}
MEGABYTE = 1e6


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def compare(root, dataset, dimensions):
    """One row per reference configuration with both sides' measurements."""
    key = lambda codec, bits: (codec, round(float(bits) * dimensions))
    memory = {key(r["codec"], r["target_bits"]): r for r in read(root / dataset / "memory.csv")}
    rounds = {}
    for r in read(root / dataset / "speed.csv"):
        rounds.setdefault((*key(r["codec"], r["bits"]), r["threads"], r["batch"]), []).append(float(r["qps"]))
    for match in read(root / dataset / "matched.csv"):
        sides = dict(reference=key(match["reference"], match["reference_bits"]), tieredq=("tieredq", int(match["code_bits"])))
        row = dict(dataset=dataset, reference=match["reference"], reference_bits=int(match["reference_bits"]),
                   tieredq_bits_per_dim=int(match["code_bits"]) / dimensions)
        for side, cell in sides.items():
            measured = memory[cell]
            row |= {f"{side}_recall10": float(match[f"{side}_recall10"]),
                    f"{side}_ram_mb": float(measured["ram_accounted_bytes"]) / MEGABYTE,
                    f"{side}_process_ram_mb": float(measured["ram_loaded_rss_bytes"]) / MEGABYTE,
                    f"{side}_disk_mb": float(measured["disk_bytes"]) / MEGABYTE,
                    f"{side}_build_s": float(measured["build_s"]),
                    f"{side}_build_peak_mb": float(measured["build_peak_rss_bytes"]) / MEGABYTE}
            row |= {f"{side}_{name}": median(rounds[(*cell, *schedule)]) for name, schedule in SPEEDS.items()}
        yield row


def saving(row, quantity):
    return 1 - row[f"tieredq_{quantity}"] / row[f"reference_{quantity}"]


def ratio(row, quantity):
    return row[f"tieredq_{quantity}"] / row[f"reference_{quantity}"]


def summary(rows):
    lines = ["| Quantity | " + " | ".join(["All", *REFERENCES.values()]) + " |", "| --- | ---: | ---: | ---: |"]
    groups = [rows, *([r for r in rows if r["reference"] == codec] for codec in REFERENCES)]
    for name, quantity in (("Index RAM saved", "ram_mb"), ("Process RAM saved", "process_ram_mb"), ("Disk saved", "disk_mb")):
        values = [[saving(r, quantity) for r in group] for group in groups]
        lines.append(f"| {name} | " + " | ".join(f"{median(v):.0%} ({min(v):.0%} to {max(v):.0%})" for v in values) + " |")
    for name, quantity, better in (("QPS ratio, 1 thread, single queries", "qps_1t", 1), ("QPS ratio, 8 threads, batch 32", "qps_8t_b32", 1),
                                   ("Build time ratio", "build_s", -1), ("Build peak RAM ratio", "build_peak_mb", -1)):
        values = [[ratio(r, quantity) for r in group] for group in groups]
        lines.append(f"| {name} | " + " | ".join(
            f"{median(v):.2f}× ({min(v):.2f} to {max(v):.2f}), better in {sum((x - 1) * better > 0 for x in v)}/{len(v)}" for v in values) + " |")
    return "\n".join(lines)


def savings_by_dataset(rows):
    lines = ["| Dataset | " + " | ".join(f"vs {name}" for name in REFERENCES.values()) + " |", "| --- | ---: | ---: |"]
    for dataset, (label, _) in DATASETS.items():
        cells = [" / ".join(f"{saving(r, 'ram_mb') * 100:.0f}" for r in rows if (r["dataset"], r["reference"]) == (dataset, codec)) + "%"
                 for codec in REFERENCES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def details(rows):
    lines = ["| Dataset | Reference | TieredQ bits/dim | Recall@10 (%) | Index RAM (MB) | Saved | Disk (MB) | QPS 1t | QPS 8t, b32 | Build (s) | Build peak (MB) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        pair = lambda quantity, digits: f"{r[f'reference_{quantity}']:,.{digits}f} → {r[f'tieredq_{quantity}']:,.{digits}f}"
        recall = f"{r['reference_recall10'] * 100:.1f} → {r['tieredq_recall10'] * 100:.1f}"
        lines.append(f"| {DATASETS[r['dataset']][0]} | {REFERENCES[r['reference']]} {r['reference_bits']}-bit | {r['tieredq_bits_per_dim']:.2f} | {recall} | "
                     f"{pair('ram_mb', 1)} | {saving(r, 'ram_mb'):.0%} | {pair('disk_mb', 1)} | {pair('qps_1t', 0)} | {pair('qps_8t_b32', 0)} | "
                     f"{pair('build_s', 1)} | {pair('build_peak_mb', 0)} |")
    return "\n".join(lines)


def main():
    root = Path(sys.argv[1])
    rows = [row for dataset, (_, dimensions) in DATASETS.items() for row in compare(root, dataset, dimensions)]
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("\n\n".join((summary(rows), savings_by_dataset(rows), details(rows))))


if __name__ == "__main__":
    main()
