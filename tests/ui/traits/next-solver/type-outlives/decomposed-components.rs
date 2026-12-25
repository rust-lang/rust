//@ compile-flags: -Znext-solver=globally

// The solver decomposes `T: 'a` into its components. Make sure that we still check
// each of them, both when proving them directly and when they come from a nested goal.

#![crate_type = "lib"]

struct Mixed<'b, T>(&'b (), T);

fn outlives<'a, T: 'a>() {}

fn direct_region<'a, 'b, T: 'a>() {
    outlives::<'a, Mixed<'b, T>>();
    //~^ ERROR lifetime may not live long enough
}

fn direct_param<'a, 'b: 'a, T>() {
    outlives::<'a, Mixed<'b, T>>();
    //~^ ERROR the parameter type `T` may not live long enough
}

fn direct_ok<'a, 'b: 'a, T: 'a>() {
    outlives::<'a, Mixed<'b, T>>();
}

trait Check<'a> {}
impl<'a, T: 'a> Check<'a> for T {}
fn nested<T: for<'a> Check<'a>>() {}

fn nested_region<'b, T: 'static>() {
    nested::<Mixed<'b, T>>();
    //~^ ERROR lifetime may not live long enough
}

fn nested_param<T>() {
    nested::<Mixed<'static, T>>();
    //~^ ERROR `T` does not live long enough
}

fn nested_ok<'b: 'static, T: 'static>() {
    nested::<Mixed<'b, T>>();
}
