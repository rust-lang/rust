//! Regression test for <https://github.com/rust-lang/rust/issues/126296>.
//!
//! Overlap checking for these recursive impls used to overflow with `E0275`.

//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

struct Thing;
trait IsThing {}
impl IsThing for Thing {}

trait A {}

struct Special<U>(U);
struct Wrapper<T>(T);

impl<T> A for Special<Wrapper<T>>
where
    Special<T>: A,
{
}

impl<T: IsThing> A for Special<T> {}

fn require_a<T: A>() {}

fn main() {
    require_a::<Special<Wrapper<Thing>>>();
}
