// On MSVC targets, thread-locals are accessed across crates via a shim function. But with
// -Zwhole-program-collection the thread-locals are all lowered in the crate, so we access them
// directly instead of with a shim.

//@ add-minicore
//@ aux-build: wpc_thread_local.rs
//@ compile-flags: --target x86_64-pc-windows-msvc -Copt-level=0
//@ compile-flags: -Zwhole-program-collection
//@ needs-llvm-components: x86

#![crate_type = "bin"]
#![feature(no_core)]
#![no_core]
#![no_main]

extern crate minicore;
extern crate wpc_thread_local;

// CHECK: @[[TLS:.*THREAD_LOCAL]] = dso_local thread_local global

// CHECK-LABEL: @entry()
// CHECK-NOT: call
// CHECK: call {{.*}}@llvm.threadlocal.address.p0(ptr @[[TLS]])
// CHECK-NOT: call
// CHECK: ret
#[unsafe(no_mangle)]
pub extern "C" fn entry() -> u32 {
    unsafe { wpc_thread_local::THREAD_LOCAL }
}
