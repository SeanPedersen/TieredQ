"""Run the Landmark-Nomic-768 comparison sequentially with eight CPU threads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter

import numpy as np


THREADS = 8
K = 10
SINGLE_QUERIES = 200
METHODS = ("ivfgraph", "pipnn", "scann")


def samples(data):
    base = np.load(data / "landmark_base.npy", mmap_mode="r")
    queries = np.load(data / "landmark_q.npy")
    gt = np.load(data / "landmark_gt.npy")[:, :K]
    if base.shape != (760757, 768) or queries.shape != (1000, 768) or gt.shape != (1000, K):
        raise ValueError("expected the full normalized Landmark-Nomic-768 dataset")
    if base.dtype != np.float32 or queries.dtype != np.float32:
        raise ValueError("expected float32 vectors and queries")
    return base, queries, gt


def write_native_inputs(data, output):
    for name, array in zip(("base", "q", "gt"), samples(data)):
        dtype = "<u4" if name == "gt" else "<f4"
        with (output / f"landmark_{name}.bin").open("xb") as f:
            np.asarray(array.shape, dtype="<u4").tofile(f)
            array.astype(dtype, copy=False).tofile(f)
            if name == "gt":
                np.zeros(array.shape, dtype="<f4").tofile(f)


def run(command, output, log, env):
    log_path = output / log
    with log_path.open("w") as f:
        print("Running", log_path, flush=True)
        try:
            subprocess.run(command, cwd=output, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"benchmark failed, see {log_path}") from error


def scann_builder(scann, base, variant):
    from scann.scann_ops.py.scann_builder import ReorderType

    if variant == "autopilot":
        builder = scann.scann_ops_pybind.builder(base, K, "dot_product")
        builder.autopilot(quantize=ReorderType.BFLOAT16)
        return builder
    # INT8 reranking caps Recall@10 near 0.974 on this dataset, so the tuned variant reranks in BF16.
    builder = scann.scann_ops_pybind.builder(base, K, "squared_l2")
    builder.tree(1024, 64, training_sample_size=100000, training_iterations=10, min_partition_size=20)
    builder.score_ah(4, training_sample_size=100000)
    builder.reorder(256, quantize=ReorderType.BFLOAT16)
    return builder


def scann_benchmark(data, variant):
    import scann
    from importlib.metadata import version

    base, queries, gt = samples(data)
    if version("scann") != "1.4.2":
        raise RuntimeError("expected scann==1.4.2")
    builder = scann_builder(scann, base, variant)
    builder.set_n_training_threads(THREADS)
    print(f"ScaNN {version('scann')} {variant} training_threads={builder.training_threads}", flush=True)
    print(builder.create_config(), flush=True)
    # Access the input before timing, matching the native loaders.
    np.sum(base[:, ::256])
    start = perf_counter()
    searcher = builder.build()
    print(f"Build {perf_counter() - start:.3f}s", flush=True)
    searcher.set_num_threads(THREADS)
    print(f"ScaNN query_threads={THREADS}", flush=True)
    for leaves in (8, 12, 16, 24, 32, 48, 64, 96, 128):
        for reorder in (64, 128, 256):
            kwargs = dict(leaves_to_search=leaves, pre_reorder_num_neighbors=reorder)
            searcher.search_batched_parallel(queries[:64], **kwargs)
            times = []
            for _ in range(3):
                start = perf_counter()
                ids, _ = searcher.search_batched_parallel(queries, **kwargs)
                times.append(perf_counter() - start)
            recall = sum(len(set(a).intersection(b)) for a, b in zip(ids, gt, strict=True)) / gt.size
            start = perf_counter()
            for row in queries[:SINGLE_QUERIES]:
                searcher.search(row, **kwargs)
            ms = (perf_counter() - start) * 1000 / SINGLE_QUERIES
            print(f"leaves={leaves} reorder={reorder} R@10={recall:.4f} "
                  f"QPS={len(queries) / min(times):.1f} latency={ms:.4f}ms", flush=True)
    artifacts = Path(f"scann_{variant}_index")
    artifacts.mkdir()
    searcher.serialize(str(artifacts), relative_path=True)
    size = sum(p.stat().st_size for p in artifacts.iterdir())
    print(f"storage={size} ({size / 2**20:.1f} MiB, {size / len(base):.1f} B/vec)", flush=True)


def run_pipnn(binary, output, env, variant):
    graph = f"pipnn_{variant}.graph"
    log = f"pipnn_{variant}.log"
    quantization = ["-quantize_bits", "8"] if variant == "uint8" else []
    run(
        [binary, "-base_path", "landmark_base.bin", "-query_path", "landmark_q.bin",
         "-gt_path", "landmark_gt.bin", "-graph_outfile", graph,
         "-alpha", "1.13", "-num_clusters", "1", "-fanout", "30",
         "-fanout_scheme", "10,3", "-cluster_size", "1024", "-mst_deg", "2",
         "-prune_degree", "64", "-k", str(K), "-top_level_leaders", "1000",
         "-fraction_leaders", "0.005", "-hash_bits", "12", *quantization],
        output, log, {**env, "PARLAY_NUM_THREADS": str(THREADS)},
    )
    lines = (output / log).read_text()
    build = float(re.search(r"^Build: ([\d.]+) s, workers: 8$", lines, re.M)[1])
    if quantization:
        build += float(re.search(r"^Quantization \(s\): ([\d.]+)$", lines, re.M)[1])
    rows, degree = np.fromfile(output / graph, dtype="<u4", count=2).tolist()
    edges = rows * (degree + 1) * 4
    alignment = 2**21
    graph_size = (edges + alignment - 1) // alignment * alignment + rows * 8
    vectors = rows * 768 * (1 if quantization else 4)
    size = graph_size + vectors
    with (output / log).open("a") as f:
        print(f"Total build {build:.3f}s, index size {size} bytes "
              f"({size / 2**20:.1f} MiB, {size / rows:.1f} B/vec)", file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ivfgraph-binary", type=Path)
    parser.add_argument("--pipnn-binary", type=Path)
    parser.add_argument("--openblas-dir", type=Path, help="directory with the IVFGraph OpenBLAS runtime")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    if sys.argv[1:2] == ["--scann-child"]:
        scann_benchmark(Path(sys.argv[2]), sys.argv[3])
        return
    args = parser.parse_args()
    if "ivfgraph" in args.methods and not args.ivfgraph_binary:
        parser.error("--ivfgraph-binary is required for IVFGraph")
    if "pipnn" in args.methods and not args.pipnn_binary:
        parser.error("--pipnn-binary is required for PiPNN")
    if args.openblas_dir and not (args.openblas_dir / "libopenblas.so.0").is_file():
        parser.error("--openblas-dir must contain libopenblas.so.0")

    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != THREADS:
        parser.error("run with exactly eight logical CPUs in the process affinity mask")
    data = args.data.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True)
    python = Path(sys.executable).absolute()
    thread_prefixes = ("OMP_", "GOMP_", "OPENBLAS_", "GOTO_", "TIEREDQ_BLAS", "PARLAY_")
    env = {name: value for name, value in os.environ.items() if not name.startswith(thread_prefixes)}
    manifest = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_affinity": affinity,
        "workers": THREADS,
        "methods": args.methods,
        "dataset_sha256": {},
    }
    for name in ("base", "q", "gt"):
        with (data / f"landmark_{name}.npy").open("rb") as f:
            manifest["dataset_sha256"][name] = hashlib.file_digest(f, "sha256").hexdigest()
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if {"ivfgraph", "pipnn"}.intersection(args.methods):
        write_native_inputs(data, output)
    for method in args.methods:
        if method == "ivfgraph":
            ivf_env = {**env, "OMP_NUM_THREADS": str(THREADS), "OMP_DYNAMIC": "FALSE",
                       "OPENBLAS_NUM_THREADS": str(THREADS), "TIEREDQ_BLAS_THREADS": str(THREADS)}
            if args.openblas_dir:
                prefix = str(args.openblas_dir.resolve())
                if env.get("LD_LIBRARY_PATH"):
                    prefix += os.pathsep + env["LD_LIBRARY_PATH"]
                ivf_env["LD_LIBRARY_PATH"] = prefix
            for mode in ("graphless", "sq8", "fp16"):
                run([args.ivfgraph_binary.resolve(), mode], output, f"ivfgraph_{mode}.log", ivf_env)
        elif method == "pipnn":
            for variant in ("uint8", "fp32"):
                run_pipnn(args.pipnn_binary.resolve(), output, env, variant)
        else:
            for variant in ("tuned", "autopilot"):
                run([python, Path(__file__).resolve(), "--scann-child", data, variant],
                    output, f"scann_{variant}.log", env)


if __name__ == "__main__":
    main()
