//@ check-pass
//@ compile-flags: -Znext-solver=globally
#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

trait Keep {}
impl Keep for u8 {}

fn send<T>() where #[rustc_may_spec] T: Send {}
fn copy<T>() where #[rustc_may_spec] T: Copy {}
fn keep<T: ?Sized>() where #[rustc_may_spec] T: Keep {}

fn generic<T: Send>() {
    // The auto-trait proof for the tuple uses the ordinary bound on T.
    send::<(T, u32)>();
}

trait Always<'a> {}
impl<'a, T> Always<'a> for T {}
fn always<'a, T>() where #[rustc_may_spec] T: Always<'a> {}

fn independent_lifetimes<'a, 'b, T>() where #[rustc_may_spec] T: Always<'a>, 'b: 'b {
    // The blanket impl decides this for every 'b.
    always::<'b, T>();
}

trait Family { type Item; }
impl Family for () { type Item = u16; }

fn main() {
    copy::<for<'a> fn(&'a u8)>();
    // The object implements its own trait. The function pointer and projected u16 have no impl.
    keep::<dyn Keep>();
    keep::<for<'a> fn(&'a u8)>();
    keep::<<() as Family>::Item>();
}
