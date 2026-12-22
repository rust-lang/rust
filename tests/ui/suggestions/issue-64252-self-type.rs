// This test checks that a suggestion to add a `self: ` parameter name is provided
// to functions where this is applicable, and that a lowercase `self` used as a type
// in such a parameter is suggested as `Self` (#124657), but only inside impls and traits
// and not when it starts a path like `self::Bar`. The generic args are only parsed to find
// `self`, so they must not cause errors of their own, and `self` in a macro argument, an
// expression or another parameter is left alone.

//@ edition:2021

use std::pin::Pin;

macro_rules! ty { (self) => { u8 } }

pub fn foo(Box<Self>) { }
//~^ ERROR expected one of `:`, `@`, or `|`, found `<`

// No `Self` outside of an impl or trait, so `self` is left alone.
pub fn free(Box<self>) { }
//~^ ERROR expected one of `:`, `@`, or `|`, found `<`

struct Bar;

impl Bar {
    fn bar(Box<Self>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    fn baz(Box<self>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    fn qux(Pin<&mut self>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    fn corge(Option<(u8, self)>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    // `self::Bar` is a module path and must be left alone.
    fn quux(Box<self::Bar>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    // FIXME: The suggestion also emits errors about const generic parameters.
    fn grault(Box<const self>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`
    //~| ERROR expected identifier, found keyword `self`
    //~| ERROR expected `:`, found `>`
    //~| ERROR unexpected `const` parameter declaration

    // Only the `>` is missing, `y: &str` is fine.
    fn garply(Box<Self, y: &str) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`
    //~| ERROR expected a trait, found type

    fn waldo(Box<ty!(self)>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    fn fred(Box<[u8; self.len()]>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    fn plugh(Box<([u8; { 1 }], self)>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    // Only the type of this parameter is changed, not the one of `y`.
    fn xyzzy(Box<[u8; 1 << 1]>, y: ty!(self)) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`

    // Not the first parameter, so no `self: ` suggestion.
    fn thud(&self, Box<self>) { }
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`
}

trait Trait {
    fn foo(Box<self>);
    //~^ ERROR expected one of `:`, `@`, or `|`, found `<`
}

fn main() { }
