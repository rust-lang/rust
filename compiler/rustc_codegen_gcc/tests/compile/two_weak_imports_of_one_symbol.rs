// Compiler:
//   status: error
//   stderr:
//     ...
//     error: symbol `missing_symbol` is already defined
//     ...

// Each weak import defines an internal global holding the symbol's address, named after the
// symbol: the second import of one symbol must be reported as a duplicate definition.

#![feature(linkage)]
#![crate_type = "lib"]

unsafe extern "C" {
    #[linkage = "extern_weak"]
    #[link_name = "missing_symbol"]
    static FIRST: ();
}

unsafe extern "C" {
    #[linkage = "extern_weak"]
    #[link_name = "missing_symbol"]
    static SECOND: ();
}

pub fn read_both() -> (*const i32, *const i32) {
    unsafe { (&raw const FIRST as _, &raw const SECOND as _) }
}
