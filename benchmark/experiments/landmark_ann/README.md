# Landmark-Nomic-768 comparison

The runner uses all 760,757 base rows and 1,000 queries from the unit-normalized [VIBE Landmark-Nomic-768 file](https://huggingface.co/datasets/vector-index-bench/vibe/blob/main/landmark-nomic-768-normalized.hdf5). Supply `landmark_base.npy`, `landmark_q.npy`, and `landmark_gt.npy` exported from the HDF5 datasets `train`, `test`, and `neighbors`, respectively. The runner records their hashes, CPU affinity, and thread budget in `protocol.json`.

Each method builds and searches in a separate process. IVFGraph verifies eight OpenMP workers and eight OpenBLAS threads before timing. PiPNN verifies eight Parlay workers. ScaNN explicitly sets eight training threads and eight parallel search threads. ScaNN runs two variants: its `autopilot` configuration with BF16 reranking, and a tuned tree + AH configuration (squared L2, 1,024 leaves, 4 dims/block, BF16 reranking). ScaNN's INT8 reranking caps Recall@10 near 0.974 on this dataset, even though its candidate lists hold all true neighbors. The runner clears inherited overrides for these libraries and sets only the variables each method uses.

Build timing starts with the FP32 base loaded and includes training and index construction. PiPNN UINT8 adds its measured base quantization time. Its search timings use prequantized queries, as in its upstream benchmark driver. Throughput is the best of three 1,000-query batches after warmup. Single-query latency is the mean over the first 200 queries.

## Build the drivers

Build the TieredQ Release static library with OpenMP and OpenBLAS, then compile the IVFGraph driver. This command uses a TieredQ build with io_uring enabled.

```sh
dir=benchmark/experiments/landmark_ann
g++ -std=c++20 -O3 -march=native -fopenmp -I include \
    "$dir/ivfgraph.cpp" build/libtieredq.a -lopenblas -luring -ldl -o /tmp/landmark-ivfgraph
```

For PiPNN, use commit `443a328dc71a3b7be753d52ca2b3c9a4ba77f3fd`, ParlayLib `51017699dcc421f80479cdb238d3092233ad0d26`, and Eigen 3.4.0. The standalone driver build needs Abseil and Highway development libraries. Apply the benchmark patch to the upstream checkout.

```sh
git -C "$pipnn_source" apply "$PWD/$dir/pipnn.patch"
cmake -S "$dir" -B /tmp/landmark-pipnn -DCMAKE_BUILD_TYPE=Release \
    -DPIPNN_SOURCE_DIR="$pipnn_source" -DPARLAY_INCLUDE_DIR="$parlay_include" \
    -DEIGEN_INCLUDE_DIR="$eigen_include"
cmake --build /tmp/landmark-pipnn -j
```

## Run

Install NumPy and `scann==1.4.2` in the Python environment. Run with eight logical CPUs in the process affinity mask and a fresh output directory. Set `openblas_dir` to an LP64 OpenBLAS runtime directory. The README measurements use the pthread build of OpenBLAS 0.3.29, extracted locally from the Debian package. [OpenBLAS package and checksum](https://packages.debian.org/trixie/amd64/libopenblas0-pthread/download)

```sh
python "$dir/run.py" --data "$vibe_dir" --output "$results_dir" \
    --ivfgraph-binary /tmp/landmark-ivfgraph --pipnn-binary /tmp/landmark-pipnn/pipnn \
    --openblas-dir "$openblas_dir"
```

The runner writes one log per index build and records recall, QPS, and single-query latency for each search setting.
