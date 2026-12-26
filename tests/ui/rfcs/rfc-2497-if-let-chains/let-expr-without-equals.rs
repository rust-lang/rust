//! Regression test for <https://github.com/rust-lang/rust/issues/168174>.
//@ edition: 2024

fn issue_example() {
    if let Some(x) = Some(1i32) && let x.abs() {}
    //~^ ERROR expected a pattern, found an expression
}

fn without_chain(x: i32) {
    if let x.abs() {}
    //~^ ERROR expected a pattern, found an expression
}

fn while_loop(x: i32) {
    while let x.abs() {}
    //~^ ERROR expected a pattern, found an expression
}

fn boolean_condition(x: i32) {
    if true && let x.is_positive() {}
    //~^ ERROR expected a pattern, found an expression
}

fn returns_option(x: i32) {
    if let x.checked_abs() {}
    //~^ ERROR expected a pattern, found an expression
}

fn returns_result(x: &str) {
    if let x.parse::<i32>() && true {}
    //~^ ERROR expected a pattern, found an expression
}

struct S;

impl S {
    fn check(&self) -> bool {
        true
    }
}

fn user_defined_method(s: S) {
    if let s.check() {}
    //~^ ERROR expected a pattern, found an expression
}

fn mid_chain(x: i32) {
    if true && let x.is_positive() && true {}
    //~^ ERROR expected a pattern, found an expression
}

fn unresolved() {
    if let y.abs() {}
    //~^ ERROR expected a pattern, found an expression
    //~| ERROR cannot find value `y`
}

fn followed_by_valid_let(x: i32) {
    if let x.is_positive() && let Some(_y) = Some(1) {}
    //~^ ERROR expected a pattern, found an expression
}

fn two_malformed(x: i32) {
    if let x.is_positive() && let x.checked_abs() {}
    //~^ ERROR expected a pattern, found an expression
    //~| ERROR expected a pattern, found an expression
}

fn unknown_method(x: i32) {
    if let x.nope() {}
    //~^ ERROR expected a pattern, found an expression
    //~| ERROR no method named `nope`
}

fn has_equals(x: i32) {
    if let x.abs() = 1 {}
    //~^ ERROR expected a pattern, found an expression
}

fn in_or(x: i32) {
    if true || let x.is_positive() {}
    //~^ ERROR `||` operators are not supported in let chain conditions
}

fn before_or(x: i32) {
    if let x.is_positive() || true {}
    //~^ ERROR `||` operators are not supported in let chain conditions
}

fn in_parens(x: i32) {
    if (let x.is_positive()) {}
    //~^ ERROR expected expression, found `let` statement
}

fn not_a_condition(x: i32) {
    let result = let x.checked_abs();
    //~^ ERROR expected expression, found `let` statement
    //~| ERROR expected a pattern, found an expression
    //~| ERROR expected one of
}

fn main() {}
