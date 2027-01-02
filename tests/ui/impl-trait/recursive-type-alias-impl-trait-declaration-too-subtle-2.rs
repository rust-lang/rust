#![feature(type_alias_impl_trait)]
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[next] known-bug: trait-system-refactor-initiative#143
//@[old] check-pass

pub type Foo = impl PartialEq<(Foo, i32)>;

#[define_opaque(Foo)]
fn foo() -> Foo {
    Bar
}

struct Bar;

impl PartialEq<(Foo, i32)> for Bar {
    fn eq(&self, _other: &(Foo, i32)) -> bool {
        true
    }
}

fn main() {}
