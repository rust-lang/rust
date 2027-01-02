// Check that resolved RTN paths correctly induce trait object lifetime defaults.
// issue: <https://github.com/rust-lang/rust/issues/151662>
//
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver
#![feature(return_type_notation)]

trait Outer<'a, T: ?Sized + 'a> {
    fn f() -> impl Sized;
}

fn g<'r, T: Outer<'r, dyn Inner + 'static>>()
where
    // We deduce `dyn Inner + 'r` just like in the case above.
    <T as Outer<'r, dyn Inner>>::f(..):
    //[old]~^ ERROR mismatched types
    //[next]~^^ ERROR lifetime bound not satisfied
{}

trait Inner {}

fn main() {}
