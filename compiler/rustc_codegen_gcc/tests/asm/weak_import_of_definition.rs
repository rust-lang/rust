//@ assembly-output: emit-asm
//@ compile-flags: -Copt-level=0

// A weak import of a symbol that the crate defines leaves the definition strong: a backend that
// declares the import as weak also emits the definition as weak, so another object can replace it.

#![feature(linkage)]
#![crate_type = "lib"]

// CHECK-NOT: {{^[[:space:]]*\.weak[[:space:]]}}
// CHECK: {{^"?weak_target"?:}}
// CHECK-NOT: {{^[[:space:]]*\.weak[[:space:]]}}

#[unsafe(no_mangle)]
pub static weak_target: i32 = 3;

unsafe extern "C" {
    #[linkage = "extern_weak"]
    #[link_name = "weak_target"]
    static WEAK_TARGET: ();
}

#[unsafe(no_mangle)]
pub fn weak_target_address() -> *const i32 {
    unsafe { &raw const WEAK_TARGET as _ }
}
