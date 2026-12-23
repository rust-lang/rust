// Fix ICE when using other macros with autodiff. (#152889)
//@check-pass
#![feature(macro_attr)]
#![feature(autodiff)]
#![allow(non_snake_case)]
macro_rules! forward_referenced_attr {
    attr() {$($tt:tt)*} => {$($tt)*}
}

use std::autodiff::autodiff_reverse;

#[autodiff_reverse(Active)]
#[forward_referenced_attr]
fn foo() {}

fn main(){}
