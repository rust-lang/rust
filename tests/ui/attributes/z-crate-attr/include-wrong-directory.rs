// A path in a crate attribute that misses the file by one directory gets the same diagnostics as
// the same path written at the top of the crate root.

//@ normalize-stderr: "`: .*" -> "`: $$FILE_NOT_FOUND_MSG"
//@ compile-flags: -Zcrate-attr=doc=include_str!("z-crate-attr/auxiliary/include.rs")
//@ compile-flags: -Zcrate-attr=doc=include_str!("../auxiliary/include.rs")

fn main() {}

//~? ERROR cannot resolve relative path in non-file source `<crate attribute>`
//~? ERROR cannot resolve relative path in non-file source `<crate attribute>`
