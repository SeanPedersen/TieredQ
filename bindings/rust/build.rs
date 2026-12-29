use std::{env, path::PathBuf};

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    println!("cargo:rerun-if-changed=src/bridge.cpp");
    println!("cargo:rerun-if-changed={}", root.join("src").display());
    println!("cargo:rerun-if-changed={}", root.join("include").display());
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .include(root.join("include"))
        .flag("-O3")
        .flag("-ffp-contract=off")
        .flag("-Wno-misleading-indentation")
        .file(root.join("src/tieredq.cpp"))
        .file(root.join("src/tieredq_decode.cpp"))
        .file(root.join("src/tieredq_manifolds.cpp"))
        .file(root.join("src/tieredq_linalg_gemm.cpp"))
        .file(root.join("src/tieredq_linalg_lapack.cpp"))
        .file("src/bridge.cpp")
        .compile("tieredq_bridge");
}
