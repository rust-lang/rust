// Check that resolved RTN paths correctly induce trait object lifetime defaults.
// issue: <https://github.com/rust-lang/rust/issues/151662>
//
//@ check-pass
#![feature(return_type_notation)]

trait Outer<'a, T: ?Sized + 'a> {
    fn f() -> impl Sized;
}

fn f<'r, T: Outer<'r, dyn Inner + 'r>>()
where
    // We deduce `dyn Inner + 'r` from bound `'a` on ty param `T` of trait `Outer`. Previously, we
    // would deduce `dyn Inner + 'static` (thus leading to a region error) as we didn't consider
    // RTN paths to be eligible containers and fell back to item signature default `'static`.
    <T as Outer<'r, dyn Inner>>::f(..):
{}

trait Inner {}

fn main() {}
