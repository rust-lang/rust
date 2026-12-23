//@ needs-offload

// Launches a kernel on an NVIDIA GPU. CI has none, so this only runs when `RUST_OFFLOAD_TEST_GPU`
// names the GPU architecture. It needs `ptxas` on the PATH:
//
//     RUST_OFFLOAD_TEST_GPU=sm_120 ./x test tests/run-make/offload/liboffload-launch

use run_make_support::llvm::llvm_bin_dir;
use run_make_support::{cmd, cwd, run, rustc};

fn main() {
    let Some(arch) = std::env::var_os("RUST_OFFLOAD_TEST_GPU") else { return };

    // A cubin, not bitcode: the offload plugins can't JIT bitcode when LLVM is a shared library
    // (llvm/llvm-project#221871).
    cmd(llvm_bin_dir().join("clang"))
        .arg("--target=nvptx64-nvidia-cuda")
        .arg(format!("-march={}", arch.to_str().unwrap()))
        .args(["-O2", "-c", "kernel.c", "-o", "device.elf"])
        .run();

    rustc()
        .input("main.rs")
        .arg("-Zunstable-options")
        .arg("-Zoffload=Host,LibOffload")
        .arg(format!("-Zoffload=DeviceImage={}", cwd().join("device.elf").display()))
        .arg("-Clto=fat")
        .run();

    run("main");
}
