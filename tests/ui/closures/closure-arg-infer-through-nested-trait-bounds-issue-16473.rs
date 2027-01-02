//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
//@ edition: 2021

struct Foo<'a> {
    text: &'a str,
}

struct Bar<H: Handler> {
    handler: H,
}

// Each step comes from a blanket impl, not a supertrait.
trait Handler {}
trait Dispatch {}
trait Invoke {}
trait Callback {}

impl<F: Dispatch> Handler for F {}
impl<F: Invoke> Dispatch for F {}
impl<F: Callback> Invoke for F {}
impl<F: Fn(Foo)> Callback for F {}

fn main() {
    let bar = Bar { handler: |foo| assert!(!foo.text.is_empty()) };
    (bar.handler)(Foo { text: "foo" });
}
