//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization)]
#![allow(incomplete_features)]

pub trait Read: Sized { fn read(self) -> u8; }

// Base in every version. Keep the method bodies identical to isolate changes
// to which trait obligations downstream code can prove.
impl<T> Read for T { default fn read(self) -> u8 { 0 } }

trait Keep {}
impl Keep for u16 {}
#[cfg(after_static)]
impl Keep for &'static u8 {}

// Specialized on a private trait.
#[cfg(any(keep, before_static, after_static))]
impl<T: Keep> Read for T { fn read(self) -> u8 { 0 } }

// Specialized on a bound whose trait argument mentions 'static.
#[cfg(static_arg)]
impl<T: From<&'static u8>> Read for T { fn read(self) -> u8 { 0 } }
