//! Tests that const args (arrays, tuples and ADTs) that print the same
//! but have different field types are printed with their types in E0308.
//! issue: https://github.com/rust-lang/rust/issues/162851

#![feature(min_adt_const_params, gca_min_const_items, gca_adts)]
use std::gca;
use std::marker::ConstParamTy;

#[derive(Eq, PartialEq, ConstParamTy)]
struct Wrap(u16);

#[derive(Eq, PartialEq, ConstParamTy)]
struct Named {
    x: u16,
}

struct R<const W: Wrap>;
struct U<const N: Named>;

struct S<const A: [u16; 1]>;
struct T<const B: (i32, i32)>;

fn same_value_different_type_arr_tuple() {
    let _: S<gca!([1_u16])> = S::<gca!([1_i32])>;
    //~^ ERROR: the constant `1` is not of type `u16`
    //~| ERROR: mismatched types
    //~| NOTE: expected due to this
    //~| NOTE: expected `u16`, found `i32`
    //~| NOTE: expected `[1_u16]`, found `[1_i32]`
    //~| NOTE: expected struct `S<[1_u16]>`
    //~| NOTE: found struct `S<[1_i32]>`

    let _: T<gca!((1i32, 1i32))> = T::<gca!((1u16, 1u16))>;
    //~^ ERROR: mismatched types
    //~| ERROR: the constant `1` is not of type `i32`
    //~| NOTE: expected due to this
    //~| NOTE: expected `i32`, found `u16`
    //~| NOTE: expected `(1_i32, 1_i32)`, found `(1_u16, 1_u16)`
    //~| NOTE: expected struct `T<(1_i32, 1_i32)>`
    //~| NOTE: found struct `T<(1_u16, 1_u16)>`
}

fn same_value_different_type_wrap() {
    let _: R<gca!(Wrap(1_u16))> = R::<gca!(Wrap(1_i32))>;
    //~^ ERROR: mismatched types
    //~| ERROR: the constant `1` is not of type `u16`
    //~| NOTE: expected due to this
    //~| NOTE: expected `u16`, found `i32`
    //~| NOTE: expected `Wrap(1_u16)`, found `Wrap(1_i32)`
    //~| NOTE: expected struct `R<Wrap(1_u16)>`
    //~| NOTE: found struct `R<Wrap(1_i32)>`
}

fn same_value_different_type_named() {
    let _: U<gca!(Named { x: 1_u16 })> = U::<gca!(Named { x: 1_i32 })>;
    //~^ ERROR: mismatched types
    //~| ERROR: the constant `1` is not of type `u16`
    //~| NOTE: expected due to this
    //~| NOTE: expected `u16`, found `i32`
    //~| NOTE: expected `Named { x: 1_u16 }`, found `Named { x: 1_i32 }`
    //~| NOTE: expected struct `U<Named { x: 1_u16 }>`
    //~| NOTE: found struct `U<Named { x: 1_i32 }>`
}

fn same_type_different_value() {
    let _: S<gca!([1_u16])> = S::<gca!([2_u16])>;
    //~^ ERROR: mismatched types
    //~| NOTE: expected due to this
    //~| NOTE: expected `[1]`, found `[2]`
    //~| NOTE: expected struct `S<[1]>`
    //~| NOTE: found struct `S<[2]>`
}

fn main() {}
