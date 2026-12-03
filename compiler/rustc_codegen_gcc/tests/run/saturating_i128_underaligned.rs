// Compiler:
//
// Run-time:
//   status: 0

// A value loaded from an under-aligned or over-aligned place gets a GCC type with stacked
// alignment attributes. `is_i128()` didn't recognize such a type, so `to_unsigned()` returned the
// signed type and the overflow branch of `saturating_add`/`saturating_sub` used arithmetic shifts
// instead of logical ones, giving `-1` instead of `i128::MAX` (and `-2` instead of `i128::MIN`).

#![feature(core_intrinsics)]
#![allow(internal_features)]

use std::hint::black_box;
use std::intrinsics;

#[repr(C, packed)]
struct Packed {
    _pad: u8,
    value: i128,
}

#[repr(align(32))]
struct OverAligned {
    value: i128,
}

// (lhs, rhs, expected)
const ADD_CASES: [(i128, i128, i128); 4] =
    [(i128::MAX, 1, i128::MAX), (i128::MIN, -1, i128::MIN), (5, 1, 6), (-5, -1, -6)];
const SUB_CASES: [(i128, i128, i128); 4] =
    [(i128::MIN, 1, i128::MIN), (i128::MAX, -1, i128::MAX), (5, 1, 4), (-5, -1, -4)];

#[inline(never)]
fn add_from_bytes(x: &[u8; 16], rhs: i128) -> i128 {
    i128::from_ne_bytes(*x).saturating_add(rhs)
}

#[inline(never)]
fn sub_from_bytes(x: &[u8; 16], rhs: i128) -> i128 {
    i128::from_ne_bytes(*x).saturating_sub(rhs)
}

#[inline(never)]
fn add_packed(x: &Packed, rhs: i128) -> i128 {
    x.value.saturating_add(rhs)
}

#[inline(never)]
fn sub_packed(x: &Packed, rhs: i128) -> i128 {
    x.value.saturating_sub(rhs)
}

#[inline(never)]
fn add_read_unaligned(x: &[u8; 17], rhs: i128) -> i128 {
    let value = unsafe { x.as_ptr().add(1).cast::<i128>().read_unaligned() };
    value.saturating_add(rhs)
}

#[inline(never)]
fn sub_read_unaligned(x: &[u8; 17], rhs: i128) -> i128 {
    let value = unsafe { x.as_ptr().add(1).cast::<i128>().read_unaligned() };
    value.saturating_sub(rhs)
}

#[inline(never)]
fn add_over_aligned(x: &OverAligned, rhs: i128) -> i128 {
    x.value.saturating_add(rhs)
}

#[inline(never)]
fn sub_over_aligned(x: &OverAligned, rhs: i128) -> i128 {
    x.value.saturating_sub(rhs)
}

// The debug run uses opt-level=0, where MIR inlining is off, so the method variants above don't
// reproduce the bug there. Calling the intrinsics directly does.
#[inline(never)]
fn add_packed_intrinsic(x: &Packed, rhs: i128) -> i128 {
    intrinsics::saturating_add(x.value, rhs)
}

#[inline(never)]
fn sub_packed_intrinsic(x: &Packed, rhs: i128) -> i128 {
    intrinsics::saturating_sub(x.value, rhs)
}

fn to_bytes(value: i128) -> [u8; 16] {
    value.to_ne_bytes()
}

fn to_packed(value: i128) -> Packed {
    Packed { _pad: 0, value }
}

fn to_offset_bytes(value: i128) -> [u8; 17] {
    let mut bytes = [0; 17];
    bytes[1..].copy_from_slice(&value.to_ne_bytes());
    bytes
}

fn to_over_aligned(value: i128) -> OverAligned {
    OverAligned { value }
}

macro_rules! check {
    ($name:literal, $make:ident, $add:ident, $sub:ident) => {{
        for (lhs, rhs, expected) in ADD_CASES {
            let place = black_box($make(lhs));
            assert_eq!(
                $add(&place, black_box(rhs)),
                expected,
                "{}: {lhs}.saturating_add({rhs})",
                $name
            );
        }
        for (lhs, rhs, expected) in SUB_CASES {
            let place = black_box($make(lhs));
            assert_eq!(
                $sub(&place, black_box(rhs)),
                expected,
                "{}: {lhs}.saturating_sub({rhs})",
                $name
            );
        }
    }};
}

fn main() {
    check!("from_ne_bytes", to_bytes, add_from_bytes, sub_from_bytes);
    check!("packed", to_packed, add_packed, sub_packed);
    check!("read_unaligned", to_offset_bytes, add_read_unaligned, sub_read_unaligned);
    check!("align(32)", to_over_aligned, add_over_aligned, sub_over_aligned);
    check!("packed intrinsic", to_packed, add_packed_intrinsic, sub_packed_intrinsic);
}
