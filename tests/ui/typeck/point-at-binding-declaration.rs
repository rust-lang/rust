// E0308 in function call version of #55076.
fn foo(_: i32) {} //~ NOTE: function defined here

fn main() {
    let x = {
        42; //~ HELP: remove this semicolon
    };
    let y = x;
    foo(y); //~ ERROR: mismatched types
    //~^ NOTE: arguments to this function are incorrect
    //~| NOTE: expected `i32`, found `()`
}
