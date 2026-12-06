// Verify that coercing an upstream `#[track_caller]` function or trait impl method
// from a dylib into a function pointer / vtable with `-Cprefer-dynamic` does not
// mark the external declaration `hidden`, while locally instantiated `#[inline]`
// functions still get local (`internal` or `hidden`) linkage.
//
//@ needs-dynamic-linking
//@ needs-crate-type: dylib
//@ compile-flags: -Cprefer-dynamic -Copt-level=0 -Cno-prepopulate-passes
//@ aux-build:track_caller_fn_ptr_aux.rs

#![crate_type = "dylib"]

extern crate track_caller_fn_ptr_aux as aux;

#[no_mangle]
pub fn get_tracked_fn() -> fn() {
    aux::tracked
}

#[no_mangle]
pub fn get_vtable() -> &'static dyn aux::MyTrait {
    &aux::S
}

#[no_mangle]
pub fn call_inlined() {
    aux::inlined_fn();
}

// CHECK-DAG: define {{(internal|hidden)}} void @{{.*}}inlined_fn
// CHECK-DAG: declare {{(dso_local |dllimport )*}}void @{{.*}}tracked
// CHECK-DAG: declare {{(dso_local |dllimport )*}}void @{{.*}}method
// CHECK-NOT: declare {{.*}}hidden{{.*}}tracked
// CHECK-NOT: declare {{.*}}hidden{{.*}}method
