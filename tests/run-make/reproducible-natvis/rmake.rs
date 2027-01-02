//@ only-x86_64-pc-windows-msvc
//@ needs-rust-lld
//@ needs-target-std

// Regression test for #167778. The linker records NatVis paths in the PDB,
// so per-invocation temporary paths make both the PDB and executable differ.

use run_make_support::{invalid_utf8_contains, rfs, rustc};

fn build() {
    rustc().input("main.rs").debuginfo("2").linker("rust-lld").link_arg("/Brepro").run();

    invalid_utf8_contains("main.pdb", "reproducible-natvis-marker");

    rfs::read_dir_entries(".", |path| {
        if path.extension().is_some_and(|ext| ext == "natvis") {
            assert_eq!(path.file_name().unwrap(), "vis.natvis");
        }
    });
}

fn main() {
    build();

    let exe = rfs::read("main.exe");
    let pdb = rfs::read("main.pdb");

    rfs::remove_file("main.exe");
    rfs::remove_file("main.pdb");

    build();

    assert!(exe == rfs::read("main.exe"), "executables differ");
    assert!(pdb == rfs::read("main.pdb"), "PDBs differ");

    // A saved visualizer must not prevent a subsequent build from
    // embedding an updated version of the visualizer.
    rustc()
        .input("main.rs")
        .debuginfo("2")
        .linker("rust-lld")
        .link_arg("/Brepro")
        .arg("-Csave-temps")
        .run();

    let contents = rfs::read_to_string("vis.natvis");
    rfs::write(
        "vis.natvis",
        contents.replace("reproducible-natvis-marker", "updated-natvis-marker"),
    );

    rustc().input("main.rs").debuginfo("2").linker("rust-lld").link_arg("/Brepro").run();

    invalid_utf8_contains("main.pdb", "updated-natvis-marker");
}
