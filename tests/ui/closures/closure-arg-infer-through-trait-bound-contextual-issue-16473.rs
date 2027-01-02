//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

fn register(_: impl Fn(u32) -> u32) {}

fn main() {
    register(|x| x.reverse_bits());
}
