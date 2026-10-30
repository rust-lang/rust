// Check that CodeView S_OBJNAME records do not contain temporary object filenames.

//@ only-windows-msvc
//@ needs-backends: llvm

use run_make_support::{llvm, rustc};

fn main() {
    rustc().input("main.rs").arg("-g").emit("obj").output("main.obj").run();

    llvm::llvm_readobj()
        .arg("--codeview")
        .input("main.obj")
        .run()
        .assert_stdout_contains_regex(r"(?m)^[ \t]*ObjectName:[ \t]*\r?$")
        .assert_stdout_not_contains_regex(r"(?m)^[ \t]*ObjectName:[ \t]*\S");
}
