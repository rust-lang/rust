//@ compile-flags: --crate-type=lib
//@ dont-check-compiler-stderr

#![feature(rustc_attrs)]
#![allow(internal_features)]
#![no_std]

use core::marker::PhantomData;

#[rustc_dump_variances]
#[derive(
    Clone, //~ ERROR ['a: o, T: o, U: o, N: o]
    Default, //~ ERROR ['a: +, T: -, U: o, N: o]
    Debug, //~ ERROR ['a: -, T: +, U: o, N: o]
    Hash, //~ ERROR ['a: -, T: +, U: o, N: o, H: o]
    PartialEq, //~ ERROR ['a: -, T: +, U: o, N: o]
    Eq,
    PartialOrd, //~ ERROR ['a: -, T: +, U: o, N: o]
    Ord, //~ ERROR ['a: -, T: +, U: o, N: o]
)]
pub struct Mixed<'a, T, U, const N: usize>( //~ ERROR ['a: +, T: -, U: o, N: o]
    PhantomData<(&'a (), fn(T), *mut U)>,
);

#[rustc_dump_variances]
#[derive(Hash)] //~ ERROR [H: o]
pub struct Unit; //~ ERROR []
