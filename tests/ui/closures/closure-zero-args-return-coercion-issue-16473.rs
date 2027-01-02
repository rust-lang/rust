//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn() -> Box<dyn Send>> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    // The expected return type lets the closure coerce Box<u32> to Box<dyn Send>.
    register(|| Box::new(1u32));
    register(|| -> _ { Box::new(1u32) });
}
