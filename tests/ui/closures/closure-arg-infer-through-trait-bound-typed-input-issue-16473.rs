//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}

trait BinaryHandler {}
impl<F: Fn(u32, u32) -> u32> BinaryHandler for F {}

fn register_pair(_: impl BinaryHandler) {}

fn main() {
    register(|x: u32| x.reverse_bits());
    register(|x| -> u32 { x.reverse_bits() });
    register_pair(|x, y: u32| x.reverse_bits() + y);
}
