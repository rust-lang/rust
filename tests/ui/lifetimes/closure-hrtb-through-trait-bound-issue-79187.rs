//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Foo {}

impl<F> Foo for F where F: Fn(&i32) -> &i32 {}

fn take_foo(_: impl Foo) {}

fn identity<F: Fn(&i32) -> &i32>(f: F) -> F {
    f
}

fn main() {
    // The blanket impl should link the lifetimes just as the direct Fn bound does.
    take_foo(identity(|a: &i32| -> &i32 { a }));
    take_foo(|a: &i32| a);
    take_foo(|a: &i32| -> &i32 { a });
    take_foo(|a| -> &i32 { a });
    take_foo(|a: &'_ i32| -> &'_ i32 { a });
}
