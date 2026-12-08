//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] run-pass
//@[next] compile-flags: -Znext-solver
//@[next] known-bug: trait-system-refactor-initiative#314
//@[next] failure-status: 101
//@[next] dont-check-compiler-stderr
//@[next] build-fail
//@ aux-build: hygiene.rs

#![feature(view_types, decl_macro)]
#![allow(unused)]

extern crate hygiene;

use std::view::view_type;

pub macro what($name: ident) {
    struct Foo {
        bar: usize,
        $name: usize,
    }

    impl Foo {
        fn f(self: &mut view_type!(Self.{ bar, $name })) {}
    }
}

what!(bar);

struct Bar {
    r#async: (),
}

impl Bar {
    fn f(self: &hygiene::view_bar!()) {}
}

fn main() {}
