//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=domain=g
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate domain_base;
use domain_base::{DomainTrait, DomainType};

pub trait ByTrait {}
impl<T: DomainTrait> ByTrait for T {}
impl ByTrait for u8 {}

pub trait ByType {}
impl<T: std::fmt::Display> ByType for T {}
impl ByType for DomainType {}
