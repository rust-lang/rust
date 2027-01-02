#![test_runner(main)] //~ ERROR custom test frameworks are an unstable feature
#![reexport_test_harness_main = "foo"] //~ ERROR custom test frameworks are an unstable feature
#[test_case] //~ ERROR: use of unstable
fn f() {}

fn main() {}
