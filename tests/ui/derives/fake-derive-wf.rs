//@ revisions: current next
//@[next] compile-flags: -Znext-solver
//@ compile-flags: --crate-type=lib
//@ dont-check-compiler-stderr

#![no_std]
#![feature(derive_const, const_trait_impl, const_clone)]

pub struct Missing;

#[derive(Clone)]
pub struct BadClone(pub Missing); //~ ERROR E0277

#[derive(Default)]
pub struct BadDefault(pub Missing); //~ ERROR E0277

pub struct Invariant<'a>(pub core::cell::Cell<&'a str>);

impl Default for Invariant<'static> {
    fn default() -> Self {
        Self(core::cell::Cell::new(""))
    }
}

#[derive(Default)]
pub struct BadLifetime<'a>(pub Invariant<'a>);
//[current]~^ ERROR E0308
//[next]~^^ ERROR E0478

#[derive(Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub enum BadVariant {
    Bad(Missing), //~ ERROR E0277
    //~| ERROR E0277
    //~| ERROR E0277
    //~| ERROR E0277
    //~| ERROR E0277
    //~| ERROR E0277
}

#[derive(Clone)] //~ ERROR E0277
pub union NoCopy {
    pub x: u8,
}

#[derive(Clone)] //~ ERROR E0277
pub union Conditional<T> {
    pub x: core::marker::PhantomData<T>,
}

impl<T: Copy> Copy for Conditional<T> {}

#[derive(Clone)]
pub struct Ordinary;

#[derive_const(Clone)]
pub struct NotConst(pub Ordinary); //~ ERROR E0277

#[repr(packed)]
#[derive(Debug)]
pub struct Packed<T>(pub T); //~ ERROR E0277
