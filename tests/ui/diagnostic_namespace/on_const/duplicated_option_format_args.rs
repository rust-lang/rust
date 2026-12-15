//@ check-pass
#![feature(const_trait_impl, diagnostic_on_const)]

const trait MyTrait {}
struct Foo;

// Format arguments in an option that is ignored because of a duplicate
// attribute or option are still checked.
#[diagnostic::on_const(message = "first")]
#[diagnostic::on_const(message = "second {Bad}")]
//~^ WARN unknown parameter `Bad` [malformed_diagnostic_format_literals]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
impl MyTrait for Foo {}

struct Bar;

#[diagnostic::on_const(message = "first", message = "second {Bad}")]
//~^ WARN unknown parameter `Bad` [malformed_diagnostic_format_literals]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
impl MyTrait for Bar {}

struct Baz<T>(T);

// Duplicate attributes on a `const impl` with a `where` clause both lint,
// and the label underlines the impl header through the `where` clause.
#[diagnostic::on_const(message = "first")]
//~^ WARN the `diagnostic::on_const` attribute can only be applied to non-const trait implementations [misplaced_diagnostic_attributes]
#[diagnostic::on_const(message = "second")]
//~^ WARN the `diagnostic::on_const` attribute can only be applied to non-const trait implementations [misplaced_diagnostic_attributes]
//~| WARN `message` is ignored due to previous definition of `message` [malformed_diagnostic_attributes]
const impl<T> MyTrait for Baz<T>
where
    T: Copy,
{
}

fn main() {}
