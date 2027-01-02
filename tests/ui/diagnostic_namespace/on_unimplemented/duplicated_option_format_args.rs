//@ check-pass
#![feature(rustc_attrs)]

// Format arguments in an option that is ignored because of a duplicate
// attribute or option are still checked.
#[diagnostic::on_unimplemented(message = "first")]
#[diagnostic::on_unimplemented(message = "second {Bad}")]
//~^ WARN there is no parameter `Bad` on trait `Foo` [malformed_diagnostic_format_literals]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
trait Foo {}

#[diagnostic::on_unimplemented(message = "first", message = "second {Bad}")]
//~^ WARN there is no parameter `Bad` on trait `Bar` [malformed_diagnostic_format_literals]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
trait Bar {}

// Filter keys/values (including inside `all(...)`) and ignored duplicate `parent_label`
// options in `#[rustc_on_unimplemented]` are checked without the `diagnostic` help note.
#[rustc_on_unimplemented(
    on(all(BadKey = "x", Self = "&[{BadVal}]"), message = "{BadMsg}"),
    //~^ WARN there is no parameter `BadKey` on trait `Baz` [malformed_diagnostic_format_literals]
    //~| WARN there is no parameter `BadVal` on trait `Baz` [malformed_diagnostic_format_literals]
    //~| WARN there is no parameter `BadMsg` on trait `Baz` [malformed_diagnostic_format_literals]
    parent_label = "first",
    parent_label = "second {BadParent}",
    //~^ WARN there is no parameter `BadParent` on trait `Baz` [malformed_diagnostic_format_literals]
    //~| WARN `parent_label` is ignored due to previous definition of `parent_label` [malformed_diagnostic_attributes]
)]
trait Baz {}

fn main() {}
