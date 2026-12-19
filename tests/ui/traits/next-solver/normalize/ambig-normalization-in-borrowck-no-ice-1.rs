//@ compile-flags: -Znext-solver

// Regression test for <https://github.com/rust-lang/rust/issues/166942>

trait Trait {
    type Assoc;
}

struct Ambig<'a, 'b>
where
    &'a (): Trait,
    &'b (): Trait,
{
    a: <&'a () as Trait>::Assoc,
    b: &'b (),
}

fn boom<'a, 'b>(ambig: Ambig<'a, 'b>)
where
    &'a (): Trait,
    &'b (): Trait,
{
    &ambig.a;
    //~^ ERROR: type annotations needed
}

fn main() {}
