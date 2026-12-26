// Checks which items an executable collects under `-Zwhole-program-collection`. Upstream rlibs
// built with the flag don't codegen anything, so the executable has to instantiate everything the
// program uses, plus every upstream item that may be referenced by symbol name, since the collector
// can't find those by walking MIR.
//
// Items that must *not* be collected, e.g. unused upstream functions, foreign items, or anything in
// `compiler_builtins` (which is still codegened as usual, even when called), are covered by the
// fact that this test fails if any unexpected item is collected.
//
// We use `minicore` because it is built with this test's flags, so it agrees with the other crates
// on the `-Zwhole-program-collection` target modifier. The sysroot is built without it.

//@ add-minicore
// `wpc_dep` depends on `wpc_transitive_dep`, but we build both here instead of making it an
// aux-build of `wpc_dep`. Otherwise its `minicore` would be built with `wpc_dep`'s flags instead
// of ours, and the two builds of `minicore` would conflict.
//@ aux-build: wpc_transitive_dep.rs
//@ aux-build: wpc_dep.rs
//@ aux-build: wpc_compiler_builtins.rs
// Keep the calls in MIR, so the MIR inliner doesn't hide which upstream items we use.
//@ compile-flags: -Zwhole-program-collection -Copt-level=0

#![feature(no_core)]
#![no_core]
#![no_main]

extern crate minicore;
extern crate wpc_compiler_builtins;
extern crate wpc_dep;

// Local items are collected the same way as without the flag.

//~ MONO_ITEM fn entry
#[unsafe(no_mangle)]
pub extern "C" fn entry() -> u32 {
    wpc_dep::rust_fn();
    wpc_dep::inline_fn();
    wpc_dep::generic_fn(0u32);
    wpc_dep::foreign_fn();
    let ctor: fn(u32) -> wpc_dep::TupleStruct = wpc_dep::TupleStruct;
    let _ = ctor(0);
    let _ = wpc_dep::FOREIGN_STATIC;
    wpc_compiler_builtins::__wpc_builtin();
    wpc_dep::RUST_STATIC
}

fn unused_local_fn() {}

// Upstream items that may be referenced by name are always collected.

//~ MONO_ITEM fn wpc_dep::no_mangle_fn
//~ MONO_ITEM fn wpc_dep::export_name_fn
//~ MONO_ITEM fn wpc_dep::std_internal_fn
//~ MONO_ITEM static wpc_dep::NO_MANGLE_STATIC
//~ MONO_ITEM static wpc_dep::USED_STATIC
//~ MONO_ITEM fn wpc_transitive_dep::transitive_no_mangle_fn

// Other upstream items are collected when they are used.

//~ MONO_ITEM fn wpc_dep::rust_fn
//~ MONO_ITEM fn wpc_dep::private_fn
//~ MONO_ITEM fn wpc_transitive_dep::transitive_rust_fn
//~ MONO_ITEM fn wpc_dep::inline_fn
//~ MONO_ITEM fn wpc_dep::generic_fn::<u32>
//~ MONO_ITEM fn wpc_dep::TupleStruct
//~ MONO_ITEM static wpc_dep::RUST_STATIC
