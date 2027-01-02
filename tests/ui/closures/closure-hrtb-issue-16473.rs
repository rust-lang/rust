//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Handler {}
impl<F: for<'a> Fn(&'a u32) -> &'a u32> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    register(|x| x);
    let local = 1;
    register(|_| &local); //~ ERROR `local` does not live long enough
}
