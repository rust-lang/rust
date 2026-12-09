// Regression test for https://github.com/rust-lang/rust/issues/165098

//@ compile-flags: -Znext-solver=globally

trait Foo {
    fn foo() -> impl Sized
    //~^ ERROR the size for values of type `str` cannot be known at compilation time
    //~| ERROR the size for values of type `str` cannot be known at compilation time
    //~| ERROR the size for values of type `str` cannot be known at compilation time
    where
        [str]:,
        //~^ ERROR the size for values of type `str` cannot be known at compilation time
    {}
    //~^ ERROR mismatched types
}

fn main() {}
