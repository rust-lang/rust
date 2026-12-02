// Regression test for <https://github.com/rust-lang/rust/issues/166848>.
macro_rules! missing_kleene_op {
    ($($name:expr),) => {}; //~ ERROR expected one of
}

fn main() {}
