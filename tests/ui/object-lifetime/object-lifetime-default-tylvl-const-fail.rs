// Check that (direct) type-level const paths correctly induce trait object lifetime defaults.
// issue: <https://github.com/rust-lang/rust/issues/151649>
//
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver
#![feature(gca_min_const_items)]

trait Outer<'a, T: ?Sized + 'a> {
    #[rustc_always_gca]
    const K: usize;
}

impl Outer<'_, dyn Inner + 'static> for () {
    const K: usize = std::gca!(0);
}

// We deduce `dyn Inner + 'r` from bound `'a` on ty param `T` of trait `Outer`.
fn f<'r>(_: [(); std::gca!(<() as Outer<'r, dyn Inner>>::K)]) {}
//~^ ERROR lifetime may not live long enough
//[old]~| ERROR mismatched types
//[next]~| ERROR lifetime bound not satisfied

trait Inner {}

fn main() {}
