//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

trait Foo {}

impl<T: Fn(&())> Foo for T {}

fn baz<T: Foo>(_: T) {}

fn main() {
    baz(|_| ());
    //[old]~^ ERROR implementation of `FnOnce` is not general enough
    //[old]~| ERROR implementation of `Fn` is not general enough
    //[next]~^^^ ERROR Foo` is not satisfied
    baz(|x| ());
    //[old]~^ ERROR implementation of `FnOnce` is not general enough
    //[old]~| ERROR implementation of `Fn` is not general enough
    //[next]~^^^ ERROR Foo` is not satisfied
}
