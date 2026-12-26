// Normally, we would generate multiple codegen units for this crate; one for each module, rooted in
// its no_mangle function. Then each codegen unit would contain a copy of all the inline an generic
// functions that it reaches. But with -Zwhole-program-collection, our explicit goal is to
// lower all items once.

//@ add-minicore
//@ aux-build: wpc_inline_dep.rs
//@ compile-flags: -Zwhole-program-collection -Copt-level=3 -Zinline-mir=no -Ccodegen-units=2
// gcc reports an error when it can't inline an inline(always) function.
//@ ignore-backends: gcc

#![crate_type = "bin"]
#![feature(no_core)]
#![no_core]
#![no_main]

extern crate minicore;
extern crate wpc_inline_dep;

//~ MONO_ITEM fn wpc_inline_dep::inlined @@ whole_program_collection-cgu.1[External]
//~ MONO_ITEM fn wpc_inline_dep::always_inlined @@ whole_program_collection-cgu.1[External]
//~ MONO_ITEM fn wpc_inline_dep::generic::<u32> @@ whole_program_collection-cgu.1[External]

pub mod mod1 {
    //~ MONO_ITEM fn mod1::user @@ whole_program_collection-cgu.0[External]
    #[unsafe(no_mangle)]
    pub extern "C" fn user() {
        wpc_inline_dep::inlined();
        wpc_inline_dep::always_inlined();
        wpc_inline_dep::generic(0u32);
    }
}

pub mod mod2 {
    //~ MONO_ITEM fn mod2::other_user @@ whole_program_collection-cgu.0[External]
    #[unsafe(no_mangle)]
    pub extern "C" fn other_user() {
        wpc_inline_dep::inlined();
        wpc_inline_dep::always_inlined();
        wpc_inline_dep::generic(0u32);
    }
}
