//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

trait Inner {}
trait Outer: Inner {}

impl<F: Fn(u32) -> u16> Inner for F {}
impl<F: Fn(u32) -> u16> Outer for F {}

fn register<T: Outer>(_: T) {}

fn main() {
    register(|_| 0);
}
