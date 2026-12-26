"""Recall@10 and saved index size for one dataset over codecs, budgets and seeds.

One process holds the corpus and appends each finished cell to a CSV, so an interrupted run resumes. Every index is
saved, dropped and searched after a reload, so recall and size describe the same file. Nothing here is timed for
comparison: `build_s` only helps to plan runs.
Prepared base rows and queries must match the hashes of the 2026-11-05 run, whose reference points the plot reuses.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

BENCHMARK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BENCHMARK), str(BENCHMARK / "build-adapters")]

import numpy as np
from threadpoolctl import threadpool_limits

DATASETS = ("sift", "glove1m", "landmark", "gemini", "openai1m", "msmarco1m")
REFERENCE_BITS = (1, 2, 4)
TIEREDQ_BITS = (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4)
# The references' correction factors push their 4-bit points past 5 bits per dimension on low-dimensional rows.
LOW_DIMENSIONS = 256
LOW_DIMENSION_BITS = (5, 5.5)
SEARCH_BATCH = 32
TOP_K = 10
FIELDS = ["dataset", "d", "base_n", "codec", "bits", "seed", "disk_bytes", "disk_bits_per_vector", "recall10", "build_s"]


def cells(codecs, seeds, dimensions):
    tieredq = TIEREDQ_BITS + (LOW_DIMENSION_BITS if dimensions <= LOW_DIMENSIONS else ())
    return [(codec, float(bits), seed) for seed in seeds for codec in codecs
            for bits in (tieredq if codec == "tieredq" else REFERENCE_BITS)]


def finished(output):
    if not output.exists():
        return set()
    with output.open() as handle:
        return {(row["codec"], float(row["bits"]), int(row["seed"])) for row in csv.DictReader(handle)}


def verify_inputs(dataset, base, queries):
    actual = {name: hashlib.sha256(array).hexdigest() for name, array in (("base", base), ("queries", queries))}
    expected = json.loads(Path(__file__).with_name("expected_inputs.json").read_text()).get(dataset)
    if expected and actual != expected:
        raise ValueError(f"{dataset} differs from the November inputs: {actual} != {expected}")
    return actual


def build(codec, base, bits, seed, l2):
    import codec_native
    from qdrant_codec import QdrantIndex
    from run import tieredq_index
    if codec == "qdrant":
        return QdrantIndex.build(base, int(bits), l2)
    if codec == "rabitq":
        return codec_native.Index(base, int(bits), seed, False, l2)
    return tieredq_index(base, 1, seed, l2, round(bits * base.shape[1]))


def load(codec, path):
    import codec_native
    from qdrant_codec import QdrantIndex
    return QdrantIndex.load(path) if codec == "qdrant" else codec_native.Index.load(str(path), codec == "tieredq")


def measure(codec, bits, seed, arrays, l2, threads, workspace):
    from measure import recall
    base, queries, truth = arrays
    with tempfile.TemporaryDirectory(dir=workspace) as temporary:
        path = Path(temporary) / "index"
        start = time.perf_counter()
        index = build(codec, base, bits, seed, l2)
        build_s = time.perf_counter() - start
        disk_bytes = index.save(path if codec == "qdrant" else str(path))
        del index
        index = load(codec, path)
        ids = np.empty((len(queries), TOP_K), dtype=np.uint32)
        for offset in range(0, len(queries), SEARCH_BATCH):
            index.search(queries[offset:offset + SEARCH_BATCH], ids[offset:offset + SEARCH_BATCH], threads)
        del index
    return dict(d=base.shape[1], base_n=len(base), codec=codec, bits=bits, seed=seed, disk_bytes=disk_bytes,
                disk_bits_per_vector=disk_bytes * 8 / len(base), recall10=recall(truth, ids), build_s=round(build_s, 2))


def append(output, row):
    new_file = not output.exists()
    with output.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory for cells.csv and host.json")
    parser.add_argument("--codecs", nargs="+", choices=["tieredq", "rabitq", "qdrant"], default=["tieredq"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from data import prepare
    import codec_native
    threads = os.cpu_count()
    # Dataset preparation and exact truth are BLAS work; codec builds and searches run on OpenMP.
    with threadpool_limits(limits=threads):
        arrays = prepare(args.data, args.dataset)
    base, queries, _ = arrays
    hashes = verify_inputs(args.dataset, base, queries)
    (args.output / "host.json").write_text(json.dumps(dict(
        dataset=args.dataset, input_sha256=hashes, truth_sha256=hashlib.sha256(np.ascontiguousarray(arrays[2])).hexdigest(),
        threads=threads, python=platform.python_version(), avx512bw=codec_native.compiled_avx512bw,
        lscpu=subprocess.check_output(["lscpu"], text=True)), indent=2) + "\n")
    codec_native.set_threads(threads)
    output = args.output / "cells.csv"
    done = finished(output)
    with threadpool_limits(limits=1, user_api="blas"):
        for codec, bits, seed in cells(args.codecs, args.seeds, base.shape[1]):
            if (codec, bits, seed) in done:
                continue
            row = dict(dataset=args.dataset) | measure(codec, bits, seed, arrays, args.dataset == "sift", threads, args.output)
            append(output, row)
            print(f"{codec} {bits} seed={seed}: {row['disk_bits_per_vector'] / row['d']:.3f} b/dim "
                  f"R@10={row['recall10']:.4f} build={row['build_s']}s", flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
