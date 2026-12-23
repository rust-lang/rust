//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver=globally
//@[next] check-pass
#![feature(type_alias_impl_trait)]

type Foo<'a, 'b> = impl std::fmt::Debug;

#[define_opaque(Foo)]
fn foo<'x, 'y>(i: &'x i32, j: &'y i32) -> (Foo<'x, 'y>, Foo<'y, 'x>) {
    (i, j)
    //[current]~^ ERROR opaque type used twice with different lifetimes
}

fn main() {}
