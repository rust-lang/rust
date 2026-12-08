// https://github.com/rust-lang/rust/issues/66667
fn first() {
    second == 1 //~ ERROR cannot compare
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
}

fn second() {
    first == 1 //~ ERROR cannot compare
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
}

fn bar() {
    bar == 1 //~ ERROR cannot compare
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
}

fn main() {}
