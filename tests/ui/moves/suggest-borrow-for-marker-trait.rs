trait Trait {}
impl<T: ?Sized> Trait for &T {}

fn do_something(_: impl Trait) {}

fn foo(x: impl Trait) {
    let _f = || do_something(x);
    do_something(x); //~ ERROR use of moved value: `x`
}

fn main() {}
