//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

fn thing(_: impl FnOnce(&u32)) {}

fn main() {
    thing(|_| ());

    // A local closure needs the reference type before it is passed to `thing`.
    let f = |_: &u32| ();
    thing(f);
}
