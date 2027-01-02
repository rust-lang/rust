//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

fn register(_: impl Send + Sync) {}

fn main() {
    register(|x| x.reverse_bits()); //~ ERROR type annotations needed
}
