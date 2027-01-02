struct S<T> {
    x: T, //~ NOTE expected `{integer}` because of this field
}
fn main() {
    let mut s = S { x: 1 };
    s.x = (); //~ ERROR: mismatched types
    //~^ NOTE: expected due to the type of this binding
    //~| NOTE: expected integer
}
