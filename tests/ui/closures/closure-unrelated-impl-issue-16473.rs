//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

struct Other;
impl Handler for Other {}

fn register(_: impl Handler) {}

// A bound on a different concrete type cannot apply to the closure.
fn with_caller_bound()
where
    Other: Handler,
{
    register(|x| x.reverse_bits());
}

fn main() {
    with_caller_bound();
    register(Other);
    register(|x| x.reverse_bits());
}
