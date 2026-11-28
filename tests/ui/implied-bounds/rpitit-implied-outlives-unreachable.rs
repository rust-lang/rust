//@ edition: 2024
//@ ignore-compare-mode-polonius (explicit revisions)
//@ revisions: nll polonius
//@ [nll] compile-flags: -Zpolonius=off
//@ [polonius] compile-flags: -Zpolonius=next
//@ known-bug: unknown
// FIXME: this does error, but in the wrong place

// Type inference uses the unreachable call to `make_eraser` to determine the type
// of `None`. By the time borrowck runs, the call is gone from MIR, so we must
// check the implied bound when we use the opaque type in `erase`.

#![forbid(unsafe_code)]

use std::fmt::Display;

trait Erase<'a, T> {
    fn erase(value: T) -> Box<dyn Display + 'a>;
}

impl<'a, T: Display + 'a> Erase<'a, T> for () {
    fn erase(value: T) -> Box<dyn Display + 'a> {
        Box::new(value)
    }
}

trait Family<'x>: Sized {
    type Item: Display;

    fn make_eraser<'a>(_: Option<&'a Self::Item>) -> impl Erase<'a, Self::Item> {}
}

impl<'x, T: Display> Family<'x> for T {
    type Item = T;
}

fn hide_unreachable<'x, C: Family<'x>>(t: C::Item) -> Box<dyn Display + 'x> {
    fn erase<'a, T, E: Erase<'a, T>>(_: Option<E>, value: T) -> Box<dyn Display + 'a> {
        E::erase(value)
    }

    #[allow(unreachable_code)]
    let type_link = 'link: {
        break 'link None;
        Some(C::make_eraser(None))
    };

    // Using the opaque here must still require `C::Item: 'x`.
    erase(type_link, t)
}

fn main() {
    let s = String::from("hello");
    let unreachable: Box<dyn Display + 'static> = hide_unreachable::<&String>(&s);
    drop(s);
    println!("{unreachable}");
}
