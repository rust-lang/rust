// This test checks that a suggestion to add a `self: ` parameter name is provided
// to functions where this is applicable, and that a lowercase `self` used as a type
// in such a parameter is suggested as `Self` (#124657), but only inside impls and traits
// and not when it starts a path like `self::Bar`.

use std::pin::Pin;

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
}

fn main() { }
