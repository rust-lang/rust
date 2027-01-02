//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register(_: impl Handler) {}

// The bound on T cannot satisfy the obligation for the closure itself.
fn generic<T: Handler>(handler: T) {
    register(handler);
    register(|x| x.reverse_bits());
}

fn main() {
    generic(|x| x.reverse_bits());
}
