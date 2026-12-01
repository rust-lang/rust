//@ run-pass
//@ edition: 2024
//@ only-unix
//@ needs-subprocess

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn run_from_relative_path_entry(work: &std::path::Path, path_value: &str, tool_dir: &str) {
    let _ = fs::remove_dir_all(work);
    let tool_dir = work.join(tool_dir);
    fs::create_dir_all(&tool_dir).unwrap();
    let tool = tool_dir.join("relative-path-entry-tool");
    fs::write(&tool, "#!/bin/sh\necho ran >> runs\n").unwrap();
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();

    let old_path = env::var_os("PATH").unwrap();
    unsafe { env::set_var("PATH", path_value) };
    let status = Command::new("relative-path-entry-tool").current_dir(work).status();
    unsafe { env::set_var("PATH", old_path) };

    let status = status.unwrap();
    assert!(status.success());
    assert_eq!(fs::read_to_string(work.join("runs")).unwrap(), "ran\n");
}

fn main() {
    let exe = env::current_exe().unwrap();
    let base = exe.parent().unwrap().join("process-spawn-cwd-relative-path-entry");

    run_from_relative_path_entry(&base.join("relative"), "bin:/usr/bin:/bin", "bin");
    run_from_relative_path_entry(&base.join("empty"), "/usr/bin:/bin:", ".");
}
