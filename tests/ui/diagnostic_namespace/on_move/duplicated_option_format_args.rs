//@ check-pass
#![feature(diagnostic_on_move)]

// Format arguments in an option that is ignored because of a duplicate
// attribute or option are still checked.
#[diagnostic::on_move(message = "first")]
#[diagnostic::on_move(message = "second {Bad}")]
//~^ WARN unknown parameter `Bad` [malformed_diagnostic_format_literals]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
struct Foo;

#[diagnostic::on_move(message = "first", message = "second {Bad}")]
//~^ WARN unknown parameter `Bad` [malformed_diagnostic_format_literals]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
struct Bar;

fn main() {}
