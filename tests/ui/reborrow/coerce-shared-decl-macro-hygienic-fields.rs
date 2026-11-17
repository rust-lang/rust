//@ check-pass

#![feature(decl_macro, reborrow)]

use std::marker::{CoerceShared, Reborrow};

macro check($field:ident) {{
    #[derive(Reborrow, CoerceShared)]
    #[coerce_shared(Ref<'a>)]
    enum Mut<'a> {
        Variant { $field: &'a mut (), field: () },
    }

    #[derive(Clone, Copy)]
    enum Ref<'a> {
        Variant { $field: &'a (), field: () },
    }

    fn take(_: Ref<'_>) {}

    let mut value = ();
    let source = Mut::Variant { $field: &mut value, field: () };
    take(source);
    take(source);
}}

fn main() {
    check!(field);
}
