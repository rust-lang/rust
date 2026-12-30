//@ aux-build: bound_bridge.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate bound_bridge;

pub struct Key;
pub trait Foo {}
impl<T: bound_bridge::Bound> Foo for T {}
impl Foo for Key {}
