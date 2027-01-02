//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Handler {}

fn register(_: impl Handler) {}

fn generic<T: Handler>(handler: T) {
    register(handler);
    // An explicit input type isolates the missing trait implementation.
    register(|x: u32| x.reverse_bits()); //~ ERROR the trait bound
}

fn main() {}
