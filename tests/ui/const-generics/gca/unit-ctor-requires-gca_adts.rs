//! Tests that unit struct and unit variant const args inside `gca!` require `gca_adts`.
//! Regression test for <https://github.com/rust-lang/rust/issues/166203>

#![feature(gca_min_const_items, min_adt_const_params)]
use std::gca;
use std::marker::ConstParamTy;

#[derive(ConstParamTy, PartialEq, Eq)]
struct Unit;
struct Struct<const A: Unit>;

#[derive(ConstParamTy, PartialEq, Eq)]
enum E {
    A,
}
struct Enum<const X: E>;

fn main() {
    let _: Struct<{ gca!(Unit) }>;
    //~^ ERROR: complex const arguments must be placed inside of a `const` block
    let _: Struct<{ gca!(Unit {}) }>;
    //~^ ERROR: complex const arguments must be placed inside of a `const` block

    let _: Enum<{ gca!(E::A) }>;
    //~^ ERROR: complex const arguments must be placed inside of a `const` block
}
