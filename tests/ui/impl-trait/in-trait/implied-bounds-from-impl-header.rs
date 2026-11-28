//@ revisions: current next
//@ [next] compile-flags: -Znext-solver
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ known-bug: unknown

// Implied bounds on the impl header should probably be available on the impl's methods.

trait Foo<'a> {
    fn make() -> impl Sized + 'a;
}

impl<'a, T> Foo<'a> for &'a mut T {
    fn make() -> impl Sized + 'a {
        None::<T>
    }
}

trait UsesType<'a, T> {
    fn make() -> impl Sized + 'a;
}

impl<'a, T> UsesType<'a, &'a mut T> for () {
    fn make() -> impl Sized + 'a {
        None::<T>
    }
}

trait Ordinary {
    fn method();
}

impl<'a, T> Ordinary for &'a mut T {
    fn method() where T: 'a {}
}

fn main() {}
