//@ compile-flags: -Zautodiff=Enable,NoTT -Zautodiff_post_passes=function(mem2reg,instsimplify,simplifycfg) -C opt-level=3 -Clto=fat
//@ no-prefer-dynamic
//@ needs-enzyme

// A zero-sized parameter is passed with `PassMode::Ignore`, so it adds no LLVM argument and no
// value to the argument list, but it still occupies a field in the argument tuple. The pre-fix
// `get_args_from_tuple` advanced its tuple field index once per argument that was not ignored,
// so the ignored unit left every later argument one field behind: the value after it was read
// from the unit's field.
//
// `Const` suits the unit because no derivative is computed with respect to it. Keeping it between
// the differentiated parameters checks that `b` reads its own field rather than the unit's.

#![feature(autodiff)]

use std::autodiff::autodiff_reverse;

#[autodiff_reverse(d_pair, Active, Const, Active, Active)]
#[unsafe(no_mangle)]
#[inline(never)]
fn pair(a: f64, _ignored: (), b: f64) -> f64 {
    a * b
}

fn main() {
    let a = std::hint::black_box(2.0);
    let b = std::hint::black_box(3.0);
    let gradients = d_pair(a, (), b, 1.0);
    std::hint::black_box(gradients);
}

// The unit contributes no parameter, so the differentiated function takes the two scalars and
// `differeturn`, and returns the primal with one partial derivative per active argument. A value
// read from the unit's field would appear as the second operand of one of the products.
// CHECK-LABEL: define internal { double, double, double } @diffepair(double {{.*}}%a, double {{.*}}%b, double {{.*}}%differeturn)
// CHECK: %[[P:.*]] = fmul double %a, %b
// CHECK-NEXT: %[[DA:.*]] = fmul fast double %differeturn, %b
// CHECK-NEXT: %[[DB:.*]] = fmul fast double %differeturn, %a
