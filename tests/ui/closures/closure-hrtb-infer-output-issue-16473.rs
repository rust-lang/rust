//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

// With `-> _`, the inferred output must borrow from the input for every lifetime.
trait Handler {}
impl<F: for<'a> Fn(&'a String) -> &'a str> Handler for F {}

fn register(_: impl Handler) {}

fn main() {
    register(|text| -> _ { text.as_str() });
}
