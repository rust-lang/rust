//@ compile-flags: -Zautodiff=Enable,NoTT -Zautodiff_post_passes=function(mem2reg,instsimplify,simplifycfg) -C opt-level=3 -Clto=fat
//@ no-prefer-dynamic
//@ needs-enzyme

// The unit is ignored by the ABI but still occupies the first tuple field. Every value after it
// must use its own field: before the fix the tuple index advanced once per argument rather than
// once per tuple field, so the values landed one field early.

#![feature(autodiff)]

use std::autodiff::autodiff_reverse;

#[autodiff_reverse(d_first, Const, Active, Active, Active)]
#[unsafe(no_mangle)]
#[inline(never)]
fn first(_ignored: (), a: f64, b: f64) -> f64 {
    a * b
}

fn main() {
    let a = std::hint::black_box(2.0);
    let b = std::hint::black_box(3.0);
    let gradients = d_first((), a, b, 1.0);
    std::hint::black_box(gradients);
}

// The unit contributes no parameter, so the differentiated function takes the two scalars and
// `differeturn` and returns the primal with one partial derivative per active argument.
// CHECK-LABEL: define internal { double, double, double } @diffefirst(double {{.*}}%a, double {{.*}}%b, double {{.*}}%differeturn)
// CHECK: %[[P:.*]] = fmul double %a, %b
// CHECK-NEXT: %[[DA:.*]] = fmul fast double %differeturn, %b
// CHECK-NEXT: %[[DB:.*]] = fmul fast double %differeturn, %a
