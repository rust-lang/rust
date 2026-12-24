//@ compile-flags: -Zvirtual-function-elimination -Clto=fat -Zverify-llvm-ir -Copt-level=3
//@ no-prefer-dynamic
#![crate_type = "staticlib"]

use std::hint::black_box;

pub trait Super1 {
    fn s1(&self) -> i32;
}

pub trait Super2 {
    fn s2(&self) -> i32;
}

pub trait Sub: Super1 + Super2 {}

pub struct StructA;
pub struct StructB;

impl Super1 for StructA {
    fn s1(&self) -> i32 {
        black_box(1)
    }
}

impl Super2 for StructA {
    fn s2(&self) -> i32 {
        black_box(11)
    }
}

impl Sub for StructA {}

impl Super1 for StructB {
    fn s1(&self) -> i32 {
        black_box(2)
    }
}

impl Super2 for StructB {
    fn s2(&self) -> i32 {
        black_box(22)
    }
}

// CHECK-LABEL: @call_super
#[unsafe(no_mangle)]
pub fn call_super(x: &dyn Super2) -> i32 {
    // This call should not be devirtualized, x might be either A or B.
    // CHECK: call noundef i32 %{{.*}}(ptr
    x.s2()
}

#[unsafe(no_mangle)]
pub fn call_a() -> i32 {
    let a: &dyn Sub = black_box(&StructA);
    call_super(a)
}

#[unsafe(no_mangle)]
pub fn call_b() -> i32 {
    call_super(black_box(&StructB))
}
