//@ revisions: old next
//[old]~^ ERROR overflow evaluating the requirement `(fn() -> impl Handler
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
// ICE failed to resolve instance for ...
// issue: rust-lang/rust#123145
//@[old] build-fail
//@[next] check-fail

trait Handler {
    fn handle(&self) {}
}

impl<H: Handler, F: Fn() -> H> Handler for F {}

impl<L: Handler> Handler for (L,) {}

fn one() -> impl Handler {
    //[next]~^ ERROR overflow evaluating the requirement
    (one,)
    //[next]~^ ERROR overflow evaluating the requirement
}

fn main() {
    one.handle();
}
