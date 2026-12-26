//@ add-minicore
//@ no-prefer-dynamic
// Keep the calls in MIR, so the MIR inliner doesn't hide what the executable needs.
//@ compile-flags: -Zwhole-program-collection -Copt-level=0
// `wpc_transitive_dep` is built by the test, see the comment there.

#![crate_type = "rlib"]
#![feature(no_core, rustc_attrs)]
#![no_core]

extern crate minicore;
extern crate wpc_transitive_dep;

// Items that may be referenced by symbol name, which the executable must always instantiate.

#[unsafe(no_mangle)]
pub extern "C" fn no_mangle_fn() {}

#[unsafe(export_name = "renamed_fn")]
pub extern "C" fn export_name_fn() {}

#[rustc_std_internal_symbol]
pub fn std_internal_fn() {}

#[unsafe(no_mangle)]
pub static NO_MANGLE_STATIC: u32 = 0;

#[used]
static USED_STATIC: u32 = 0;

// Items that are only instantiated if the executable uses them.

pub fn rust_fn() {
    private_fn();
    wpc_transitive_dep::transitive_rust_fn();
}

fn private_fn() {}

pub fn unused_fn() {}

#[inline]
pub fn inline_fn() {}

pub fn generic_fn<T>(t: T) -> T {
    t
}

pub struct TupleStruct(pub u32);

pub static RUST_STATIC: u32 = 0;

pub static UNUSED_STATIC: u32 = 0;

// Foreign items are defined elsewhere, so they are never instantiated. Items from statically linked
// native libraries are exported like `no_mangle` items, so they would otherwise look like roots.
// `-bundle` means the library is only needed when linking the executable, which we don't do.
#[link(name = "wpc_native", kind = "static", modifiers = "-bundle")]
unsafe extern "C" {
    pub safe fn foreign_fn();
    pub safe static FOREIGN_STATIC: u32;
}
