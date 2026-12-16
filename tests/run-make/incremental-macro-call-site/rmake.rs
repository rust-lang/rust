// The span of a definition can be the call site of the macro that generated it. The call site is
// not part of the expansion's hash (`-Zrelative-expn-hash`), so when the code moves, the queries
// that return it have to depend on its position. They used to be reused with the old position.

//@ ignore-cross-compile
//@ needs-crate-type: proc-macro

use run_make_support::{rfs, rustc};

fn compile(extra: &str) {
    rustc()
        .input("lib.rs")
        .crate_type("rlib")
        .edition("2021")
        .extern_("pm", run_make_support::dynamic_lib_name("pm"))
        .incremental("incremental")
        .arg("-Zincremental-verify-ich")
        .arg("-Cdebuginfo=2")
        .arg(extra)
        .run();
}

fn main() {
    rustc().input("pm.rs").crate_type("proc-macro").run();
    let original = rfs::read_to_string("module.rs");
    for option in ["-Zrelative-expn-hash=yes", "-Zrelative-expn-hash=no"] {
        rfs::write("module.rs", &original);
        compile(option);
        // Text of other lengths ends up at the old position of each macro call.
        for lines in ["    println!();\n", "\n\n", "    // A longer comment in the function.\n"] {
            rfs::write("module.rs", original.replacen("    1\n", &format!("{lines}    1\n"), 1));
            compile(option);
        }
        rfs::remove_dir_all("incremental");
    }
}
