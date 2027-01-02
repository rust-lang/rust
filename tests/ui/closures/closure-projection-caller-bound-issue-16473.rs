//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

trait Has {
    type Item;
}

fn register(_: impl Handler) {}

// A bound on a projection currently prevents inferring a signature from the blanket impl.
fn generic<T: Has>()
where
    T::Item: Handler,
{
    register(|x| x.reverse_bits()); //~ ERROR type annotations needed
}

fn main() {}
