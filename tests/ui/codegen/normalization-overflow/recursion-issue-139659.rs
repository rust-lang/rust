//@ revisions: old next
//[old]~^ ERROR: reached the recursion limit while instantiating
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[old] build-fail
//@[next] check-fail
//@compile-flags: -Cdebuginfo=2 -Copt-level=0 --crate-type lib
trait Trait {
    type Output;
}

impl<O, F: Fn() -> O> Trait for F {
    type Output = O;
}

struct Wrap<P>(P);
struct WrapOutput<O>(O);

impl<P: Trait> Trait for Wrap<P> {
    type Output = WrapOutput<P::Output>;
}

fn wrap<P: Trait>(x: P) -> impl Trait {
    Wrap(x)
}

fn consume<P: Trait>(_: P) -> P::Output {
    unimplemented!()
}

pub fn recurse() -> impl Sized {
    //[next]~^ ERROR overflow evaluating the requirement
    consume(wrap(recurse))
    //[next]~^ ERROR overflow evaluating the requirement `fn() -> impl Sized {recurse}: Trait`
    //[next]~| ERROR overflow evaluating the requirement `recurse::{opaque#0} == _`
    //[next]~| ERROR overflow evaluating whether `impl Trait` is well-formed
    //[next]~| ERROR overflow evaluating whether `impl Trait` is well-formed
    //[next]~| ERROR overflow evaluating whether `<impl Trait as Trait>::Output` is well-formed
}
pub fn main() {}
