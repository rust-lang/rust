//! Regression test for <https://github.com/rust-lang/rust/issues/167626>.
//! A broken type in an associated type constraint must not be reported as
//! an unstable associated const equality.

fn my_iter() -> impl Iterator<Item = (&'static, u16)> {
    //~^ ERROR expected expression, found `,`
    //~| ERROR expected type, found `,`
    std::iter::once(("hello", 3))
}

fn main() {}
