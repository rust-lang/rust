// Test that with -Zwhole-program-collection, all used items are lowered as part of the executable.
// Normally these items would been linked against.

//@ add-minicore
//@ aux-build: wpc_symbols.rs
//@ compile-flags: --target x86_64-unknown-linux-gnu -Copt-level=0
//@ compile-flags: -Zwhole-program-collection
//@ needs-llvm-components: x86

#![crate_type = "bin"]
#![feature(no_core)]
#![no_core]
#![no_main]

extern crate minicore;
extern crate wpc_symbols;

// CHECK-DAG: @llvm.used = {{.*}}USED_STATIC
// CHECK-DAG: @{{.*}}USED_STATIC = dso_local constant
// CHECK-DAG: define dso_local {{.*}}@no_mangle_fn()
// CHECK-DAG: define hidden {{.*}}@{{.*}}std_internal_fn()
// CHECK-DAG: define internal {{.*}}@{{.*}}rust_fn()

#[unsafe(no_mangle)]
pub extern "C" fn entry() -> u32 {
    wpc_symbols::rust_fn()
}
