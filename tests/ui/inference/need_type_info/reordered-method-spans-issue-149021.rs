//! Regression test for https://github.com/rust-lang/rust/issues/149021.
//! A macro can reorder the tokens of a method call. Rewriting it as a fully qualified
//! call must not produce overlapping edits.

macro_rules! call {
    ($method:tt $args:tt, $receiver:tt) => { $receiver.$method $args };
    ($arg:tt, $receiver:tt.$method:tt) => { $receiver.$method($arg) };
}

struct X;

impl Into<String> for X {
    fn into(self) -> String {
        String::new()
    }
}

trait Convert<T> {
    fn convert(&self, _: u8) {}
}

impl<T> Convert<T> for X {}

fn no_args(value: X) {
    call!(into(), value);
    //~^ ERROR type annotations needed
}

fn with_arg(value: X) {
    call!(0, value.convert);
    //~^ ERROR type annotations needed
}

fn main() {}
