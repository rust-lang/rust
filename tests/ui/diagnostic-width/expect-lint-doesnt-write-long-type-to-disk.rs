//@ run-pass
//@ compile-flags: --diagnostic-width=10 -Zwrite-long-types-to-disk=yes
// Ensure that expected lints do *not* write long type paths to disk,
// as they are not shown to the user. Issue #166293.
#![expect(improper_ctypes_definitions, dead_code)]

extern "C" fn foo(_: Option<Option<Option<Option<Option<Option<Option<Option<i32>>>>>>>>) {}

fn main() -> Result<(), ()> {
    let mut found_long_type_file = false;
    for entry in std::fs::read_dir("./").unwrap() {
        let Ok(entry) = entry else { continue };
        let path = entry.path().display().to_string();
        if path.contains(".long-type-") {
            println!("{path}: {:?}", std::fs::read_to_string(entry.path()));
            let _ = std::fs::remove_file(entry.path());
            found_long_type_file = true;
        }
    }
    if found_long_type_file {
        // We generated a `.long-type` file even though the lint that would generate it is `expect`.
        Err(())
    } else {
        Ok(())
    }
}
