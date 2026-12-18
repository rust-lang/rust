//@ run-rustfix
fn main() {
    let x = 32;
    println!("{x!r}");
    //~^ ERROR invalid format string: python's `!r` conversion is not supported in rust format strings
    println!("{x!s}");
    //~^ ERROR invalid format string: python's `!s` conversion is not supported in rust format strings
    println!("{0!r}", x);
    //~^ ERROR invalid format string: python's `!r` conversion is not supported in rust format strings
}
