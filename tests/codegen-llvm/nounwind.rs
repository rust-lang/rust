//@ aux-build:nounwind.rs
//@ compile-flags: -C no-prepopulate-passes -C panic=abort -C metadata=a
//@ ignore-android

#![crate_type = "lib"]

extern crate nounwind;

#[no_mangle]
pub fn foo() {
    nounwind::bar();
    // CHECK: @foo() unnamed_addr #[[IDX:[0-1]]]
    // CHECK: @bar() unnamed_addr #[[IDX]]
    // CHECK: attributes #[[IDX]] = { {{.*}}nounwind{{.*}} }
}
