//@ edition:2021
//@ check-pass

#![feature(try_blocks_heterogeneous)]

macro_rules! demo {
    ($($stmt:stmt)*) => {};
}

demo! {
    let _: dyn
    { v }
}

#[cfg(false)]
fn body_is_ident() -> dyn { v }

#[cfg(false)]
fn body_is_path_with_args() -> dyn { f::<()> }

#[cfg(false)]
fn body_is_sum() -> dyn { v + w }

#[cfg(false)]
fn body_is_label() -> dyn { 'a: loop {} }

#[cfg(false)]
fn try_block_type() { try bikeshed dyn { v } }

#[cfg(false)]
impl dyn { m!(); }

#[cfg(false)]
fn closure_in_param_type(_: [u8; { let _c = || -> dyn { v }; 0 }]) {}

#[cfg(false)]
fn closure_in_generic_arg() -> Option<[u8; { let _c = || -> dyn { v }; 0 }]> { None }

#[cfg(false)]
fn closure_arg_in_call() { foo(|| -> dyn { v }, x) }

fn main() {}
