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
        .flag("-fopenmp")
        .flag("-ffp-contract=off")
        .flag("-Wno-misleading-indentation")
        .file(root.join("src/tieredq.cpp"))
        .file(root.join("src/tieredq_decode.cpp"))
        .file("src/bridge.cpp")
        .compile("tieredq_bridge");
    println!("cargo:rustc-link-lib=openblas");
    println!("cargo:rustc-link-lib=gomp");
    println!("cargo:rustc-link-lib=dl");
}
