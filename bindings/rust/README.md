# TieredQ Rust codec bindings

These bindings expose the native TieredQ inner-product codec. They currently
support Linux with a C++20 GCC toolchain, OpenMP, and OpenBLAS with LAPACK.
The crate compiles the codec source from this repository; it is not published
to crates.io. Add a Git dependency pinned to a TieredQ commit, or use a local
path to `bindings/rust`.

```rust
use tieredq::Codec;

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let vectors: Vec<f32> = (0..32 * 8).map(|i| (i as f32 * 0.21).sin()).collect();
let codec = Codec::train(&vectors, 8, 32, 7)?; // 32 code bits per vector
let encoded = codec.encode(&vectors)?;
let restored = Codec::from_bytes(&codec.to_bytes()?)?;
let reconstructions = restored.decode(&encoded)?;
let scores = restored.score(&vectors[..8], &encoded)?; // one query, 32 scores
# Ok(())
# }
```

Inputs are contiguous row-major `f32` slices. Codes are contiguous rows of
`bytes_per_vector()` bytes, including codec metadata. Score output is query-major.
A codec owns native state; load separate models on separate threads. C++ and
OpenBLAS may use their own threads; set `OMP_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to control nested parallelism.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 cargo test --manifest-path bindings/rust/Cargo.toml
```
