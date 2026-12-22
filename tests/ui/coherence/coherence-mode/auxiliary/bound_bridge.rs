//@ aux-build: other_domain.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate other_domain;
pub use other_domain::OtherDomainTrait as Bound;
