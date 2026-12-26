//@ compile-flags: -Znext-solver=globally

// The defining crate sets the type of specialization used.

#![cfg_attr(full, feature(specialization))]
#![cfg_attr(any(minimal, combined), feature(min_specialization))]
#![cfg_attr(any(lifetime, combined), feature(lifetime_dependent_specialization))]
#![feature(rustc_attrs)]
#![allow(incomplete_features, internal_features)]

// The exemption makes this pair eligible for minimal specialization.
#[unsafe(rustc_allow_lifetime_dependent_specialization)]
pub trait Keep {}
impl Keep for &'static u8 {}

pub trait Read: Sized { fn read(self) -> u8; }
// Base
impl<T> Read for T { default fn read(self) -> u8 { 1 } }
// Specialized
impl<T: Keep> Read for T { fn read(self) -> u8 { 2 } }
