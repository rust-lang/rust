//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
//@ edition: 2021

struct Foo<'a> {
    _s: &'a str,
}

struct Bar<H: Handler> {
    handler: H,
}

trait Handler {
    fn handle<'a>(&'a self, foo: Foo<'a>);
}

impl<F> Handler for F
where
    F: Fn(Foo),
{
    fn handle<'a>(&'a self, foo: Foo<'a>) {
        self(foo)
    }
}

fn main() {
    let foo = Foo { _s: "foo" };
    let bar = Bar { handler: |_f| {} };
    (bar.handler)(foo);
}
