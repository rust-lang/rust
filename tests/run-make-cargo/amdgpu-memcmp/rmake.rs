// Check that compiling for the amdgpu target has memory intrinsics like memcmp.

//@ needs-llvm-components: amdgpu
//@ needs-rust-lld

#![deny(warnings)]

use run_make_support::{cargo, llvm_objdump, path};

fn main() {
    let target_dir = path("target");

    cargo()
        .args(&[
            "build",
            "--lib",
            "--manifest-path",
            "Cargo.toml",
            "-Zbuild-std=core",
            "--target",
            "amdgcn-amd-amdhsa",
        ])
        .env("RUSTFLAGS", "-Ctarget-cpu=gfx900")
        // Check that there are no linker warnings
        .env("CARGO_BUILD_WARNINGS", "deny")
        .env("CARGO_TARGET_DIR", &target_dir)
        .run();

    llvm_objdump()
        .input("target/amdgcn-amd-amdhsa/debug/amdgpu_memcmp.elf")
        .arg("--syms")
        .run()
        // Check that there is no undefined (memcmp) symbol
        .assert_stdout_not_contains("UND")
        // Check that foo is exported
        .assert_stdout_contains("foo");
}
