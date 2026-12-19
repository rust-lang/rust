#![deny(warnings)]

use run_make_support::{cargo, llvm_filecheck, path, recursive_find_files, target};

fn main() {
    let target_dir = path("target");

    cargo()
        .args(&[
            "build",
            "--bin",
            "main",
            "--manifest-path",
            "Cargo.toml",
            "-Zbuild-std",
            "--target",
            &target(),
        ])
        .env("RUSTFLAGS", "-Zwhole-program-collection --emit=llvm-ir")
        .env("CARGO_TARGET_DIR", &target_dir)
        .env("CARGO_BUILD_BUILD_DIR", &target_dir)
        .env("RUSTC_BOOTSTRAP", "1")
        // Visual Studio 2022 requires that the LIB env var be set so it can
        // find the Windows SDK.
        .env("LIB", std::env::var("LIB").unwrap_or_default())
        .run();

    // The .ll file is emitted as an intermediate build artifacts.
    // Do not hardcode the path.
    let mut ir_files = recursive_find_files(&target_dir.join(target()).join("debug"), |path| {
        let file_name = path.file_name().unwrap().to_str().unwrap();
        file_name.starts_with("main") && file_name.ends_with(".ll")
    });
    assert_eq!(ir_files.len(), 1, "expected exactly one .ll file: {ir_files:?}");
    let ir_file = ir_files.pop().unwrap();

    llvm_filecheck().patterns("main.rs").input_file(ir_file).run();
}
