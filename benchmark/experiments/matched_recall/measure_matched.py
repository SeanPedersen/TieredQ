"""TieredQ against RaBitQ and Qdrant TQ+ at matched recall@10: disk, RAM, build time and speed (seed 0).

`measure_matched.py references|match|speed DATASET --curves CSV --data DIR --output DIR`
- references: builds and serves RaBitQ and TQ+ at 1, 2 and 4 bits, each phase in a fresh process (measure_memory.py).
- match: one TieredQ index per reference, at the budget where the measured TieredQ recall curve (points.csv of the
  recall_storage experiment) crosses the reference's recall. A miss shifts the curve through the measured point and
  tries again, interpolating once measured budgets lie on both sides of the target, at most MAX_ATTEMPTS indexes per
  reference; the closest one is the match (matched.csv).
- speed: completes the match phase (indexes on disk are reused), then runs three rounds over the references and their matches, codecs interleaved, so slow host drift hits all alike.
Needs build-adapters on PYTHONPATH and an idle host.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

BENCHMARK = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BENCHMARK), str(BENCHMARK / "build-adapters")]

from measure_memory import BUILD_THREADS, FIELDS, cell_name, load_index, to_row

DIMENSIONS = {"sift": 128, "glove1m": 200, "landmark": 768, "gemini": 768, "openai1m": 1536, "msmarco1m": 1024}
REFERENCES = [(codec, bits) for bits in (1, 2, 4) for codec in ("rabitq", "qdrant")]
SEED = 0
RECALL_TOLERANCE = 0.003
MAX_ATTEMPTS = 6
BUDGET_STEP_BITS = 8  # codes are stored in whole bytes
ROUNDS = 3
TIMED_QUERIES = 256
SCHEDULES = [(1, 1), (8, 32)]
MATCH_FIELDS = ["dataset", "reference", "reference_bits", "reference_recall10", "code_bits", "tieredq_recall10"]
SPEED_FIELDS = ["dataset", "codec", "bits", "round", "threads", "batch", "qps", "p50_ms", "p95_ms"]


def logit(recall):
    return math.log(recall / (1 - recall))


def recall_curve(path, dataset):
    """TieredQ (code bits, logit recall@10) points, ascending."""
    with path.open() as handle:
        return sorted((float(r["requested_bits"]) * DIMENSIONS[dataset], logit(float(r["recall10_mean"])))
                      for r in csv.DictReader(handle) if r["dataset"] == dataset and r["codec"] == "tieredq")


def solve_budget(curve, target):
    """Code bits where the piecewise linear curve reaches `target`; its first segment extends below the curve."""
    upper = next((i for i, (_, value) in enumerate(curve) if value >= target), len(curve) - 1)
    (bits0, value0), (bits1, value1) = curve[max(upper, 1) - 1], curve[max(upper, 1)]
    bits = bits0 + (bits1 - bits0) * (target - value0) / (value1 - value0)
    return max(BUDGET_STEP_BITS, round(bits / BUDGET_STEP_BITS) * BUDGET_STEP_BITS)


def curve_value(curve, bits):
    upper = next((i for i, (point, _) in enumerate(curve) if point >= bits), len(curve) - 1)
    (bits0, value0), (bits1, value1) = curve[max(upper, 1) - 1], curve[max(upper, 1)]
    return value0 + (value1 - value0) * (bits - bits0) / (bits1 - bits0)


def make_spec(dataset, data, codec, bits=1, code_bits=0):
    spec = dict(dataset=dataset, seed=SEED, data=str(data.resolve()), quick=True, codec=codec, bits=bits)
    return spec | (dict(code_bits=code_bits) if code_bits else {})


def label_bits(spec):
    return spec["code_bits"] / DIMENSIONS[spec["dataset"]] if spec.get("code_bits") else spec["bits"]


def append(path, fields, row):
    new_file = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def report_progress(phase, dataset, done, total, start):
    elapsed = time.perf_counter() - start
    print(f"PROGRESS {phase} {dataset} {done}/{total} ({done / total:.0%}), elapsed {elapsed / 60:.1f} min, "
          f"ETA {elapsed / done * (total - done) / 60:.1f} min", flush=True)


def measure_cell(spec, output):
    """Build and serve one index in fresh processes (kept on disk); returns its recall@10."""
    cell = output / cell_name(spec)
    if not (cell / "serve.json").exists():
        cell.mkdir(parents=True, exist_ok=True)
        env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": str(BUILD_THREADS),
                            "BENCH_SEED": str(SEED)}
        for phase in ("build", "serve"):
            subprocess.run([sys.executable, str(BENCHMARK / "measure_memory.py"), "--worker", phase, "--spec",
                            json.dumps(spec), "--cell", str(cell)], env=env, check=True)
        built, served = (json.loads((cell / f"{phase}.json").read_text()) for phase in ("build", "serve"))
        row = to_row(spec, built, served) | dict(target_bits=label_bits(spec))
        append(output / "memory.csv", FIELDS, row)
        print(f"{cell.name}: R@10 {row['recall10']:.4f}, disk {row['disk_bytes'] / 1e6:.1f} MB, steady RAM "
              f"{row['ram_loaded_rss_bytes'] / 1e6:.1f} MB, build {row['build_s']:.1f} s", flush=True)
    return json.loads((cell / "serve.json").read_text())["recall10"]


def references_phase(dataset, args):
    start = time.perf_counter()
    for done, (codec, bits) in enumerate(REFERENCES, 1):
        measure_cell(make_spec(dataset, args.data, codec, bits), args.output)
        report_progress("references", dataset, done, len(REFERENCES), start)


def next_budget(tried, target, curve):
    """Interpolates between the measured budgets around `target`, or shifts the curve through the closest one."""
    below = [bits for bits, recall in tried.items() if recall < target]
    above = [bits for bits, recall in tried.items() if recall >= target]
    if below and above and max(below) < min(above):
        return solve_budget([(bits, logit(tried[bits])) for bits in (max(below), min(above))], logit(target))
    closest = min(tried, key=lambda bits: abs(tried[bits] - target))
    return solve_budget(curve, logit(target) - logit(tried[closest]) + curve_value(curve, closest))


def match_reference(dataset, target, curve, args):
    """The (code bits, recall@10) closest to `target` among at most MAX_ATTEMPTS measured budgets."""
    tried = {}
    code_bits = solve_budget(curve, logit(target))
    while code_bits not in tried and len(tried) < MAX_ATTEMPTS:
        recall = tried[code_bits] = measure_cell(make_spec(dataset, args.data, "tieredq", code_bits=code_bits), args.output)
        if abs(recall - target) <= RECALL_TOLERANCE:
            break
        code_bits = next_budget(tried, target, curve)
    return min(tried.items(), key=lambda item: abs(item[1] - target))


def match_phase(dataset, args):
    curve, start = recall_curve(args.curves, dataset), time.perf_counter()
    matches = []
    for done, (codec, bits) in enumerate(REFERENCES, 1):
        target = measure_cell(make_spec(dataset, args.data, codec, bits), args.output)
        code_bits, recall = match_reference(dataset, target, curve, args)
        matches.append(dict(zip(MATCH_FIELDS, (dataset, codec, bits, target, code_bits, recall))))
        print(f"MATCH {dataset} {codec} {bits}b {target:.4f} -> TieredQ {code_bits} bits {recall:.4f}", flush=True)
        report_progress("match", dataset, done, len(REFERENCES), start)
    (args.output / "matched.csv").unlink(missing_ok=True)
    for match in matches:
        append(args.output / "matched.csv", MATCH_FIELDS, match)


def speed_specs(dataset, args):
    """Each reference followed by its match, an index shared by two references once."""
    with (args.output / "matched.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    specs = {}
    for row in rows:
        for spec in (make_spec(dataset, args.data, row["reference"], int(row["reference_bits"])),
                     make_spec(dataset, args.data, "tieredq", code_bits=int(row["code_bits"]))):
            specs.setdefault(cell_name(spec), spec)
    return list(specs.values())


def speed_phase(dataset, args):
    import measure
    from data import prepare
    from threadpoolctl import threadpool_limits
    measure.REPEATS = 1
    match_phase(dataset, args)
    specs = speed_specs(dataset, args)
    _, queries, truth = prepare(args.data, dataset)
    queries, truth = queries[:TIMED_QUERIES].copy(), truth[:TIMED_QUERIES]
    done, total, start = 0, ROUNDS * len(specs), time.perf_counter()
    (args.output / "speed.csv").unlink(missing_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for round_number in range(ROUNDS):
            for spec in specs if round_number % 2 == 0 else specs[::-1]:
                index = load_index(spec, args.output / cell_name(spec))
                for threads, batch in SCHEDULES:
                    timed = measure.measure(index, queries, truth, threads, batch)
                    append(args.output / "speed.csv", SPEED_FIELDS, dict(
                        dataset=dataset, codec=spec["codec"], bits=label_bits(spec), round=round_number, threads=threads,
                        batch=batch, **{key: timed[key] for key in ("qps", "p50_ms", "p95_ms")}))
                del index
                done += 1
                report_progress("speed", dataset, done, total, start)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    phases = dict(references=references_phase, match=match_phase, speed=speed_phase)
    parser.add_argument("phase", choices=phases)
    parser.add_argument("dataset", choices=DIMENSIONS)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    phases[args.phase](args.dataset, args)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
