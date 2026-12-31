#![feature(autodiff)]

use std::autodiff::autodiff_reverse;

// rustc reorders this tuple s.t. the f32 will come first. Our typetree should mirror that.
#[autodiff_reverse(d_test2, Duplicated, Active)]
#[no_mangle]
fn test_shufle(tuple: &(u8, f32, u8)) -> f32 {
    tuple.0 as f32 + tuple.1 * 2.0 + tuple.2 as f32 * 3.0
}

#[autodiff_reverse(d_test, Duplicated, Active)]
#[no_mangle]
fn test_tuple(tuple: &(f64, f64, f64)) -> f64 {
    tuple.0 + tuple.1 * 2.0 + tuple.2 * 3.0
}

fn main() {
    let tuple = (1.0, 2.0, 3.0);
    let mut d_tuple = (0.0, 0.0, 0.0);
    let _result = d_test(&tuple, &mut d_tuple, 1.0);
    let tuple = (1, 2.0, 3);
    let mut d_tuple = (0, 0.0, 0);
    let _result = d_test2(&tuple, &mut d_tuple, 1.0);
}
