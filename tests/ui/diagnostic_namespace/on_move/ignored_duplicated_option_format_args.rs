//@ check-pass
#![feature(diagnostic_on_move)]

// Format arguments in an option that is ignored because of a duplicate
// attribute are not checked.
#[diagnostic::on_move(message = "first")]
#[diagnostic::on_move(message = "second {Bad}")]
//~^ WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
struct Foo;

fn main() {}
