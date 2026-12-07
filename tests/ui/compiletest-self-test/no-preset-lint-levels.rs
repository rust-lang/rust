//! Check that `no-preset-lint-levels` stops compiletest from passing its preset lint level flags,
//! so that `unused` and `unused_parens` keep rustc's default `warn` level.

//@ check-pass
//@ no-preset-lint-levels

fn main() {
    let x = (1);
    //~^ WARN unused variable
    //~| WARN unnecessary parentheses
}
