// Incremental diagnostic replay must not reference deleted long-type files.
// See https://github.com/rust-lang/rust/issues/167660.

use run_make_support::{rfs, rustc};

fn compile() -> String {
    let stderr = rustc()
        .input("lib.rs")
        .emit("metadata")
        .output("out.rmeta")
        .incremental("incr")
        .arg("--diagnostic-width=40")
        .arg("-Zwrite-long-types-to-disk=yes")
        .run()
        .stderr_utf8();

    assert_eq!(stderr.matches("warning: `extern` fn").count(), 2, "{stderr}");
    assert_eq!(stderr.matches("--verbose").count(), 2, "{stderr}");
    stderr
}

fn main() {
    let cold = compile();
    let files: Vec<_> = cold
        .lines()
        .filter(|line| line.contains(".long-type-"))
        .map(|line| line.split('\'').nth(1).unwrap())
        .collect();

    assert_eq!(files.len(), 2, "{cold}");
    assert_ne!(files[0], files[1]);
    assert!(!rfs::read(files[0]).is_empty());
    assert!(!rfs::read(files[1]).is_empty());

    // Both files are still available on the first replay.
    let warm = compile();
    assert!(warm.contains(files[0]));
    assert!(warm.contains(files[1]));

    // Only the remaining file should be advertised.
    rfs::remove_file(files[1]);

    let replay = compile();
    assert!(replay.contains(files[0]));
    assert!(!replay.contains(files[1]));
}
