#![feature(diagnostic_on_type_error)]

#[diagnostic::on_type_error(note = "unknown {Bad} and disallowed {Self}")]
//~^ WARN unknown parameter `Bad` [malformed_diagnostic_format_literals]
//~| WARN unknown parameter `Self` [malformed_diagnostic_format_literals]
struct UnknownParam<T>(T);

#[diagnostic::on_type_error(note = "no generics")]
struct NoGenerics;
//~^ WARN `#[diagnostic::on_type_error]` only supports exactly one ADT generic parameter, but found `0` [malformed_diagnostic_attributes]

#[diagnostic::on_type_error(note = "lifetime only")]
struct LifetimeOnly<'a>(&'a ());
//~^ WARN `#[diagnostic::on_type_error]` only supports exactly one ADT generic parameter, but found `0` [malformed_diagnostic_attributes]

#[diagnostic::on_type_error(note = "first {Bad1}")]
//~^ WARN unknown parameter `Bad1` [malformed_diagnostic_format_literals]
#[diagnostic::on_type_error(note = "second {Bad2}")]
//~^ WARN unknown parameter `Bad2` [malformed_diagnostic_format_literals]
struct DuplicateTwoGenerics<T, U>(T, U);
//~^ WARN `#[diagnostic::on_type_error]` only supports exactly one ADT generic parameter, but found `2` [malformed_diagnostic_attributes]

fn main() {
    let _: UnknownParam<i32> = 1i32;
    //~^ ERROR mismatched types
}
