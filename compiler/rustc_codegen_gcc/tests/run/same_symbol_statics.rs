// Compiler:
//
// Run-time:
//   status: 0

// Every declaration of a symbol denotes the same object: a backend that gives an extern static its
// own declaration lets the optimizer return a stale value after a store through the other name.

#![feature(linkage)]
#![allow(non_upper_case_globals)]

use std::hint::black_box;
use std::ptr;

#[unsafe(no_mangle)]
static mut counter: i32 = 0;

#[unsafe(no_mangle)]
static weak_target: i32 = 3;

unsafe extern "C" {
    #[link_name = "counter"]
    static mut COUNTER: i32;
    #[link_name = "\u{1}counter"]
    static mut COUNTER_THROUGH_MARKER: i32;
    #[linkage = "extern_weak"]
    #[link_name = "weak_target"]
    static WEAK_TARGET: ();
}

#[inline(never)]
fn write_through_extern(value: i32) -> i32 {
    unsafe {
        counter = value;
        COUNTER = value + 1;
        counter
    }
}

#[inline(never)]
fn write_through_marker(value: i32) -> i32 {
    unsafe {
        counter = value;
        COUNTER_THROUGH_MARKER = value + 1;
        counter
    }
}

fn main() {
    assert_eq!(write_through_extern(black_box(10)), 11);
    assert_eq!(write_through_marker(black_box(20)), 21);
    unsafe {
        assert!(ptr::eq(black_box(&raw const WEAK_TARGET as *const i32), &raw const weak_target));
    }
}
