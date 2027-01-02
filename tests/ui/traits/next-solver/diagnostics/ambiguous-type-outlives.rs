// Regression test for <https://github.com/rust-lang/rust/issues/166746>.
//@ compile-flags: -Znext-solver

trait Trait<T> {}
impl<U> Trait<&U> for () {}

fn foo<T>() {}

fn bar<T>() -> T
where
    (): Trait<T>,
{
    loop {}
}

fn turbofish() {
    foo::<&_>(); //~ ERROR type annotations needed [E0282]
}

fn where_bound() {
    bar(); //~ ERROR type annotations needed [E0282]
}

fn main() {}
