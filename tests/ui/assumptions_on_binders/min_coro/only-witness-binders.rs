//@ revisions: assumptions min_coroutines
//@[assumptions] compile-flags: -Zassumptions-on-binders -Znext-solver=globally
//@[assumptions] check-pass
//@[min_coroutines] compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally

use std::marker::PhantomData;

struct WellFormed<'a, T: 'a>(PhantomData<&'a T>);

trait Trait {}

impl<'a, 'b> Trait for WellFormed<'a, &'b ()>
where
    &'b (): 'a,
{
}

struct Require
where
    for<'a, 'b> WellFormed<'a, &'b ()>: Trait;

// Full mode computes assumptions for ordinary binders, so `WellFormed<'a, &'b ()>` implies
// `'b: 'a`.
// Minimal coroutine mode leaves ordinary binders with empty assumptions and propagates the
// unsatisfied region constraint to the root instead of forcing ambiguity.
fn check(_: Require) {}
//[min_coroutines]~^ ERROR higher-ranked lifetime bound could not be satisfied

fn main() {}
