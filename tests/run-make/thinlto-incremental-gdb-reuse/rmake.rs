//! Changing one module should let ThinLTO reuse the other module's object file.
//! Both modules define the same GDB script global. If their order changes, LLVM
//! can pick a different copy of it and reoptimize the unchanged module too.
//! Here, we change each module in turn to exercise both input orders.
//! We use staticlib as it is eligible for GDB script emission. The flag
//! `-Cno-prepopulate-passes` is necessary as it skips the default optimization
//! pipeline, which permits multiple equivalent definitions of the same symbol
//! across different modules to survive until ThinLTO processes them.

//@ needs-backends: llvm
//@ needs-crate-type: staticlib
//@ needs-debug-gdb-scripts
//@ needs-target-std

use std::collections::BTreeSet;
use std::path::PathBuf;

use run_make_support::{has_suffix, llvm_dis, rfs, rustc, shallow_find_files};

fn main() {
    check_build("cold", &[], 2);
    check_build("changed_a", &["change_a"], 1);
    check_build("changed_b", &["change_a", "change_b"], 1);
    check_build("unchanged", &["change_a", "change_b"], 0);
}

fn check_build(revision: &str, cfgs: &[&str], expected_fresh: usize) {
    let mut compiler = rustc();
    compiler
        .input("independent.rs")
        .crate_type("staticlib")
        .opt()
        .debuginfo("2")
        .codegen_units(2)
        .incremental("incremental")
        .arg("-Csave-temps")
        .arg("-Cno-prepopulate-passes");
    for cfg in cfgs {
        compiler.cfg(cfg);
    }
    compiler.run();

    if revision == "cold" {
        check_symbol_emission();
    }

    let fresh = take_cgus(".no-opt.bc");
    assert_eq!(fresh.len(), expected_fresh, "fresh CGUs in {revision}: {fresh:?}");
    assert_eq!(take_cgus(".thin-lto-input.bc"), fresh, "CGUs sent to ThinLTO in {revision}");
}

fn check_symbol_emission() {
    // At least two CGUs are needed to exercise changes in ThinLTO input
    // module ordering. This ensures that our test produces exactly two.
    let files = shallow_find_files(".", |p| has_suffix(p, ".thin-lto-input.bc"));
    assert_eq!(files.len(), 2);

    // Both CGUs must define the same linkonce_odr symbol so that a change
    // in module ordering can change which definition prevails, potentially
    // invalidating ThinLTO cache keys and triggering unnecessary reoptimization.
    let mut symbol_set: BTreeSet<String> = Default::default();
    for file in files {
        let ir = llvm_dis().input(&file).args(["-o", "-"]).run().stdout_utf8();

        let symbol = ir.lines().find_map(|line| {
            let (name, definition) = line.split_once(" = ")?;

            (name.starts_with("@__rustc_debug_gdb_scripts_section_")
                && definition.starts_with("linkonce_odr "))
            .then_some(name)
        });

        symbol_set.insert(symbol.expect("missing GDB debug scripts section symbol").to_owned());
    }
    assert_eq!(symbol_set.len(), 1);
}

// Strip the snapshot suffix so A.no-opt.bc and A.thin-lto-input.bc both identify A.
// All builds share an output directory. Delete each matching snapshot after
// recording its name, or a file from an earlier build could make a reused unit
// look as though it was optimized again.
fn take_cgus(suffix: &str) -> BTreeSet<PathBuf> {
    shallow_find_files(".", |p| has_suffix(p, suffix))
        .into_iter()
        .map(|p| {
            rfs::remove_file(&p);
            p.with_extension("").with_extension("")
        })
        .collect()
}
