//! Regression test for https://github.com/rust-lang/rust/issues/41078

//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ run-rustfix

#![allow(dead_code)]
pub struct Request<'a, 'b: 'a> {
    a: &'a (),
    b: &'b (),
}

pub trait Handler: Send + Sync + 'static {
    fn handle(&self, a: &mut Request) -> Result<(),()>;
}

impl<F> Handler for F where F: Send + Sync + 'static + Fn(&mut Request) -> Result<(),()> {
    fn handle(&self, _: &mut Request) -> Result<(),()> {
        unimplemented!()
    }
}

fn make_handler(h: &'static dyn Handler) -> Box<dyn Handler> {
    Box::new(move |req| h.handle(req))
    //[next]~^ ERROR: expected `Fn(&mut Request<'_, '_>)` signature, found `{closure@$DIR/higher-ranked-closure-issue-41078.rs:26:14: 26:24}`
    //[current]~^^ ERROR: implementation of `FnOnce` is not general enough
    //[current]~| ERROR: implementation of `FnOnce` is not general enough
    //[current]~| ERROR: implementation of `FnOnce` is not general enough
    //[current]~| ERROR: implementation of `Fn` is not general enough
    //[current]~| ERROR: implementation of `Fn` is not general enough
    //[current]~| ERROR: implementation of `Fn` is not general enough
}

fn main() {}
