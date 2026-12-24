//@ only-linux
//@ only-64bit
//@ ignore-cross-compile

use run_make_support::{CompletedProcess, has_prefix, rustc, rustdoc, shallow_find_files};

fn main() {
    // Request a stack larger than the user address space. Unlike RLIMIT_NPROC,
    // this also fails for root and is independent of other processes on the host.
    let stack = (1_u64 << 63).to_string();
    let compiler = rustc().env("RUST_MIN_STACK", &stack).print("cfg").run_fail();
    check_failure(compiler, "Ctrl-C handler thread");

    // rustdoc enters the compiler without installing rustc's Ctrl-C handler.
    let doc = rustdoc().env("RUST_MIN_STACK", &stack).edition("2024").input("-").run_fail();
    check_failure(doc, "compiler thread");

    assert!(shallow_find_files(".", |path| has_prefix(path, "rustc-ice-")).is_empty());
}

fn check_failure(output: CompletedProcess, thread: &str) {
    output
        .assert_exit_code(1)
        .assert_not_ice()
        .assert_stderr_not_contains("panicked at")
        .assert_stderr_contains(format!("failed to spawn {thread}:"))
        .assert_stderr_contains("os error")
        .assert_stderr_contains("the operating system may have reached a process or thread limit");
}
