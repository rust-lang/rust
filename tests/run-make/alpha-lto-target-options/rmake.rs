//@ only-alpha

use run_make_support::obj::BinFile;
use run_make_support::object::{Object, ObjectSection, ObjectSymbol};
use run_make_support::rustc;

fn main() {
    // The standalone object emitted by rustc still contains pre-LTO instructions.
    // Inspect the object that the final LTO pass placed in the static library.
    for cpu in [None, Some("ev6")] {
        let mut compiler = rustc();
        if let Some(cpu) = cpu {
            compiler.target_cpu(cpu);
        }
        let archive = format!("lib{}.a", cpu.unwrap_or("default"));
        compiler
            .input("lib.rs")
            .crate_type("staticlib")
            .opt_level("2")
            .arg("-Clto=fat")
            .output(&archive)
            .run();

        let mut found_add = false;
        let mut found_store = false;
        BinFile::read_path(&archive).for_each_symbol(|symbol, file, _| {
            let Ok(name @ ("alpha_add_bits" | "store_byte")) = symbol.name() else { return };
            if !symbol.is_definition() {
                return;
            }
            let section = file.section_by_index(symbol.section_index().unwrap()).unwrap();
            let body = section.data_range(symbol.address(), symbol.size()).unwrap().unwrap();
            let words = body.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
            if name == "store_byte" {
                // Both CPUs have the BWX single-byte store.
                assert!(words.clone().any(|w| w >> 26 == 0x0e), "{cpu:?}: missing stb");
                assert!(!words.clone().any(|w| w >> 26 == 0x0f), "{cpu:?}: unexpected stq_u");
                found_store = true;
            } else {
                // Floating-point instructions have an opcode in 31..26 and a function in 15..5.
                let opcodes: Vec<_> = words.map(|w| w & 0xfc00_ffe0).collect();
                assert!(opcodes.contains(&0x5800_b400), "{cpu:?}: missing IEEE addt/su");
                assert_eq!(opcodes.contains(&0x7000_0e00), cpu.is_some(), "{cpu:?}: ftoit");
                found_add = true;
            }
        });
        assert!(found_add && found_store, "{cpu:?}: missing probe in final archive");
    }
}
