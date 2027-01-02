//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

fn thing(_: impl FnOnce(&u32)) {}

fn main() {
    let f = |_| ();
    thing(f);
    //[old]~^ ERROR implementation of `FnOnce` is not general enough
    //[old]~| ERROR implementation of `FnOnce` is not general enough
    //[next]~^^^ ERROR expected `FnOnce(&u32)` signature
}
