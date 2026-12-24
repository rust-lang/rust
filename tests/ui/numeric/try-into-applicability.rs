//@ revisions: before after
//@[before] edition: 2015..2021
//@[after] edition: 2021..
//@ dont-check-compiler-stderr
//@[before] error-pattern: "suggestion_applicability":"MaybeIncorrect"
//@[after] error-pattern: "suggestion_applicability":"MachineApplicable"

// Regression test for #86581. `TryInto` joined the prelude in Rust 2021.
fn main() {
    let value: usize = 10;
    let _: u32 = value;
    //~^ ERROR mismatched types
    //~| SUGGESTION .try_into().unwrap()
}
