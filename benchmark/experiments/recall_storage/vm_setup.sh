#!/usr/bin/env bash
# Prepare a fresh Ubuntu VM: unpack-dir is the TieredQ tree; pass "qdrant" to also build the TQ+ shim.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
apt-get -qq install -y libopenblas-dev liblapack-dev liburing-dev > /dev/null
cd "$repo/benchmark"
uv sync --locked --python 3.12 --quiet
.venv/bin/python -c 'from adapters_build import build_adapters; build_adapters()'
if [ "${1:-}" = qdrant ]; then
  qdrant=$repo/../qdrant
  git init -q "$qdrant"
  git -C "$qdrant" fetch -q --depth 1 https://github.com/qdrant/qdrant 222b2e44ab1c3f17e8246396ead6558e45041df7
  git -C "$qdrant" checkout -q FETCH_HEAD
  .venv/bin/python codec_adapters/qdrant_turboquant_plus/patch_qdrant.py "$qdrant"
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1 > /dev/null 2>&1
  apt-get -qq install -y protobuf-compiler > /dev/null
  cd codec_adapters/qdrant_turboquant_plus/native
  RUSTFLAGS='-C target-cpu=native -C opt-level=3' CFLAGS='-O3 -march=native -ffp-contract=off' \
    "$HOME/.cargo/bin/cargo" build --release --locked
  cd "$repo/benchmark"
fi
PYTHONPATH=build-adapters .venv/bin/python -m unittest test_adapters test_reference
echo SETUP_OK
