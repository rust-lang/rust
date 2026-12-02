//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver
//@ reference: attributes.diagnostic.do_not_recommend.syntax

trait Foo {}
trait Bar {}
trait Baz {}
trait Boo {}
trait Woo {}
trait A {}
trait B {}
trait C {}

#[diagnostic::do_not_recommend(if, crate, do yeet, false, dyn, abstract, gen, not_accepted)]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> Foo for T where T: Send {}

#[diagnostic::do_not_recommend(not_accepted = "foo")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> Bar for T where T: Send {}

#[diagnostic::do_not_recommend(not_accepted(42))]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> Baz for T where T: Send {}

#[diagnostic::do_not_recommend(x = y + z)]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> Boo for T where T: Send {}

#[diagnostic::do_not_recommend(position = message)]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> Woo for T where T: Send {}

#[diagnostic::do_not_recommend()]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> A for T where T: Send {}

#[diagnostic::do_not_recommend(position = "foo")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> B for T where T: Send {}

#[diagnostic::do_not_recommend(position)]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T> C for T where T: Send {}

fn main() {}
