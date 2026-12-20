//@ needs-offload

// Test `LibOffload` flag usage and the default `omptarget` when not using it.

use run_make_support::{cwd, rfs, rustc};

fn main() {
    rfs::write(cwd().join("device.elf"), [0u8; 8]);

    rustc()
        .input("main.rs")
        .arg("-Zunstable-options")
        .arg("-Zoffload=Host")
        .arg(format!("-Zoffload=DeviceImage={}", cwd().join("device.elf").display()))
        .arg("-Clto=fat")
        .arg("--print=link-args")
        .run()
        .assert_stdout_contains(r#""-lomptarget""#)
        .assert_stdout_contains(r#""-lomp""#)
        .assert_stdout_not_contains(r#""-lLLVMOffload""#);

    rustc()
        .input("main.rs")
        .arg("-Zunstable-options")
        .arg("-Zoffload=Host,LibOffload")
        .arg(format!("-Zoffload=DeviceImage={}", cwd().join("device.elf").display()))
        .arg("-Clto=fat")
        .arg("--print=link-args")
        .run()
        .assert_stdout_not_contains(r#""-lomptarget""#)
        .assert_stdout_not_contains(r#""-lomp""#)
        .assert_stdout_contains(r#""-lLLVMOffload""#);
}
