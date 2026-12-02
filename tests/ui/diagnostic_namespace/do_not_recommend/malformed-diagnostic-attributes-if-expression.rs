//@ check-pass
//@ reference: attributes.diagnostic.do_not_recommend.syntax

trait Foo {}

#[diagnostic::do_not_recommend(if not_accepted)]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl Foo for () {}

fn main() {}
