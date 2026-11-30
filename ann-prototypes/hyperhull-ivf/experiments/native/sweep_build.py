"""Build-parameter sweep on the process-isolated hyperhull frontier (GH #67): one bench_fair.py worker per config.

Prints build s (coarse / graph stage s), peak build MB and 1-thr µs at Recall@10 ≥ 0.90 / 0.95 / 0.99 per config.
The first config is the baseline and runs again at the end to bracket host drift.

Usage:
  uv run python experiments/native/sweep_build.py dbpedia [--threads 8] '{}' '{"sample_rows_per_list": 64}' ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE.parents[1] / ".cache"
TARGETS = ("0.90", "0.95", "0.99")


def run(dataset: str, n: int, threads: int, overrides: str, tag: str) -> dict:
    cmd = [sys.executable, str(HERE / "bench_fair.py"), dataset, "--n", str(n), "--methods", "hyperhull",
           "--threads", str(threads), "--hh", overrides, "--tag", tag]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    size = f"{n // 1000}k" if n > 0 else "full"
    return json.loads((CACHE_DIR / f"fair_{dataset}_{size}_hyperhull_{tag}.json").read_text(encoding="utf-8"))


def row(label: str, rec: dict) -> str:
    st = rec["build_stats"]
    lat = " ".join(f"{rec['targets'][t]['us']:6.1f}" if t in rec["targets"] else "   N/R" for t in TARGETS)
    return (f"{label:<52} {rec['build_s']:6.2f} {st['coarse_s']:5.2f} {st['graph_s']:5.2f} "
            f"{rec['build_peak_mb']:6.0f} | {lat} | {rec['max_recall']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("dbpedia", "sift", "glove"))
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    print(f"{'config':<52} {'build':>6} {'coars':>5} {'graph':>5} {'peakMB':>6} | {'us@.90':>6} {'us@.95':>6} "
          f"{'us@.99':>6} | max R", flush=True)
    order = list(enumerate(args.configs)) + [(0, args.configs[0])]
    for pos, (i, cfg) in enumerate(order):
        rec = run(args.dataset, args.n, args.threads, cfg, f"sweep{i}_{pos}")
        print(row(cfg, rec), flush=True)


if __name__ == "__main__":
    main()
