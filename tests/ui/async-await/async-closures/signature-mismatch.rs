//@ edition: 2024
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

fn foo(_: impl AsyncFn(&i32)) {}

fn main() {
    foo(async |x: i32| {});
    //~^ ERROR type mismatch in closure arguments
    let c = async || {};
    foo(c);
    //~^ ERROR closure is expected to take 1 argument, but it takes 0 arguments
}
