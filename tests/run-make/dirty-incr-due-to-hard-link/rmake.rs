//@ needs-asm-support
//@ ignore-cross-compile
// FIXME: remove the ignore gcc once fixed.
//@ ignore-backends: gcc

// Regression test for the incremental bug in <https://github.com/rust-lang/rust/issues/139407>.
//
// A detailed explanation is described in <https://github.com/rust-lang/rust/pull/139453>,
// however the gist of the issue is that hard-linking temporary files can interact strangely
// across incremental sessions that are not finalized due to errors originating from the
// codegen backend.

use run_make_support::{is_windows, run, run_in_tmpdir, rustc};

fn main() {
    let mut flag_sets = vec![vec!["-Csave-temps"]];
    if !is_windows() {
        flag_sets.push(vec!["-Cdebuginfo=1", "-Csplit-debuginfo=unpacked"]);
    }
    for flags in flag_sets {
        run_in_tmpdir(|| {
            let mk_rustc = || {
                let mut rustc = rustc();
                rustc.input("test.rs").incremental("incr").args(&flags).output("test");
                rustc
            };

            mk_rustc().cfg("rpass1").run();

            run("test");

            mk_rustc().cfg("cfail2").run_fail();

            mk_rustc().cfg("rpass3").run();

            run("test");
        });
    }
}
