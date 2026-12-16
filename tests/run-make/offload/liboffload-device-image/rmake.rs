//@ needs-offload

use run_make_support::{bin_name, cwd, llvm_nm, rfs, rustc};

fn main() {
    let path = &"device.elf";
    let message = b"1337H4CK";
    rfs::write(cwd().join(path), message);
    let binary = &bin_name("main");
    let offload_symbol = "__rust_offload_device_image";

    rustc()
        .input("main.rs")
        .arg("-Zunstable-options")
        .arg("-Zoffload=Host,LibOffload")
        .arg(format!("-Zoffload=DeviceImage={}", cwd().join(path).display()))
        .arg("-Clto=fat")
        .run();

    llvm_nm().input(binary).run().assert_stdout_contains(offload_symbol);
    assert!(rfs::read(binary).windows(message.len()).any(|n| n == message));

    rustc()
        .input("main.rs")
        .arg("-Zunstable-options")
        .arg("-Zoffload=Host")
        .arg(format!("-Zoffload=DeviceImage={}", cwd().join(path).display()))
        .arg("-Clto=fat")
        .run();

    llvm_nm().input(binary).run().assert_stdout_not_contains(offload_symbol);
    assert!(!rfs::read(binary).windows(message.len()).any(|n| n == message));
}
