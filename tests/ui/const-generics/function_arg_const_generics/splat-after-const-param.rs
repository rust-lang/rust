#![feature(function_arg_const_generics, gca_adts, min_adt_const_params)]
#![feature(splat)]
fn middle(const N: usize, #[rustc_splat] 1: u32) {}
//~^ ERROR `const` parameters and `#[rustc_splat]` are not allowed in the same function argument list
//~| ERROR E0005
fn main() {}
