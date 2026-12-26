// Check that compiling for the amdgpu target which needs LTO works with a default
// cargo configuration.

//@ needs-llvm-components: amdgpu
//@ needs-rust-lld

#![deny(warnings)]

use run_make_support::{cargo, path};

fn main() {
    let target_dir = path("target");

    for flags in &[["--release"].as_slice(), &[]] {
        println!("\nFlags: {flags:?}");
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
            .args(flags)
            .env("RUSTFLAGS", "-Ctarget-cpu=gfx900")
            // Check that there are no linker warnings
            .env("CARGO_BUILD_WARNINGS", "deny")
            .env("CARGO_TARGET_DIR", &target_dir)
            .run();
    }
}
