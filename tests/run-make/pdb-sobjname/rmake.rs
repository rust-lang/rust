// Check that temporary object filenames do not leak into S_OBJNAME records
// in the final PDB.

//@ only-windows-msvc
// Reason: PDB files are specific to Windows MSVC targets.

use run_make_support::{llvm, rustc};

fn main() {
    rustc().input("main.rs").arg("-g").crate_name("my_great_crate_name").crate_type("bin").run();

    llvm::llvm_pdbutil()
        .arg("dump")
        .arg("-symbols")
        .input("my_great_crate_name.pdb")
        .run()
        .assert_stdout_not_contains_regex(r"S_OBJNAME.+my_great_crate_name.*\.o");
}
