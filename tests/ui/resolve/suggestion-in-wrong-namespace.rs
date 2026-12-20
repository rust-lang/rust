// Test for https://github.com/rust-lang/rust/issues/166750
// The suggestions should point to the span of the actual function
// definition instead of the import.

mod m {
    use std::fmt as _f;
    pub fn _f() {}
}

fn main() {
    m::f();
    //~^ ERROR cannot find function `f` in module `m`
}
