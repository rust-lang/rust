//@ check-pass
//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, trait_alias, where_clause_attrs)]
#![allow(incomplete_features)]

trait Keep {}
impl Keep for u8 {}

fn send<T>() where #[rustc_may_spec] T: Send {}
trait SendAlias = Send;
fn send_alias<T>() where #[rustc_may_spec] T: SendAlias {}
fn copy<T>() where #[rustc_may_spec] T: Copy {}
fn keep<T>() where #[rustc_may_spec] T: Keep {}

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

fn main() {
    send_alias::<*const u8>();
    copy::<fn()>();
    keep::<for<'a> fn(&'a u8)>();
}
