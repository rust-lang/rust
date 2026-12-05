//@ check-pass

#![feature(decl_macro, reborrow)]

use std::marker::{CoerceShared, Reborrow};

macro check($variant:ident) {{
    #[repr(u8)]
    #[derive(Reborrow, CoerceShared)]
    #[coerce_shared(Target<'a>)]
    enum Source<'a> {
        Variant(&'a mut u8) = 1,
        $variant(&'a mut u16) = 2,
    }

    #[repr(u8)]
    #[derive(Clone, Copy)]
    enum Target<'a> {
        $variant(&'a u16) = 2,
        Variant(&'a u8) = 1,
    }

    fn take(_: Target<'_>) {}

    let a = Source::Variant(&mut 11);
    let b = Source::$variant(&mut 257);
    take(a);
    take(b);
}}

fn main() {
    check!(Variant);
}
