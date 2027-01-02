//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}
fn send(_: impl Handler + Send + 'static) {}

fn contextual(_: impl Handler + Fn(u32) -> u32) {}

fn generic<T: Copy>() {
    register(|x| x.reverse_bits());
}

fn main() {
    generic::<u8>();
    send(|x| x.reverse_bits());
    register(|x: _| -> _ { x.reverse_bits() });
    contextual(|x| x.reverse_bits());
    register(|x: u32| -> u32 { x.reverse_bits() });
}
