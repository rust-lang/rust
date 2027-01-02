//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register<F: Handler>(_: F)
where
    F: Handler,
{
}

trait Dispatch {}
impl<F: Handler + Handler> Dispatch for F {}

fn dispatch(_: impl Dispatch) {}

fn main() {
    register(|x| x.reverse_bits());
    dispatch(|x| x.reverse_bits());
}
