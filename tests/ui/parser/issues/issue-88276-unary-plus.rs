//@ run-rustfix
#![allow(unused)]
fn main() {
    let _ = +1; //~ ERROR leading `+` is not supported
}
fn foo() {
    let _ = (1.0 + +2.0) * +3.0; //~ ERROR leading `+` is not supported
                           //~| ERROR leading `+` is not supported
}
fn bar() {
    let _ = [+3, 4+6]; //~ ERROR leading `+` is not supported
}
