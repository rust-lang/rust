//@ needs-offload

// Checks the IR of the constructor that `-Zoffload=LibOffload` adds, and that it aborts with
// liboffload's message when a call fails.

use run_make_support::{cwd, llvm_filecheck, rfs, run_fail, rustc};

fn main() {
    // No device accepts this image, so device selection fails at run time.
    rfs::write(cwd().join("device.elf"), b"1337H4CK");

    rustc()
        .input("main.rs")
        .arg("-Zunstable-options")
        .arg("-Zoffload=Host,LibOffload")
        .arg(format!("-Zoffload=DeviceImage={}", cwd().join("device.elf").display()))
        .arg("-Clto=fat")
        .emit("llvm-ir,link")
        .run();

    llvm_filecheck().patterns("main.rs").stdin_buf(rfs::read("main.ll")).run();

    run_fail("main").assert_stderr_contains("rust offload: ");
}
