// Regression test for <https://github.com/rust-lang/rust/issues/52443>

fn main() {
    [(); & { loop { continue } } ]; //~ ERROR mismatched types

    [(); loop { break }]; //~ ERROR mismatched types

    [(); {while true {break}; 0}];
    //~^ WARN denote infinite loops with

    [(); { for _ in 0usize.. {}; 0}];
    //~^ ERROR cannot use `for`
    //~| ERROR `IntoIterator` is not yet stable
    //~| ERROR cannot use `for`
    //~| ERROR `Iterator` is not yet stable
}
