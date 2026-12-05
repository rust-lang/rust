//@ check-pass

// Determining that `Sub` is dyn-compatible requires normalizing `<Self as Constant>::Output`.
// This depends on impl blocks elsewhere. Make sure we can do this.
// Due to `rustc_no_implicit_bounds`, this normalization doesn't need
// any trait bounds on `Self`.

#![feature(rustc_attrs)]
#![rustc_no_implicit_bounds]

trait Constant {
    type Output;
}
impl<T> Constant for T {
    type Output = i32;
}

trait Super {
    type Assoc;
}

trait Sub: Super<Assoc = <Self as Constant>::Output> + Super<Assoc = i32> {}

fn foo(_: &dyn Sub) {}
fn main() {}
