// Regression test for <https://github.com/rust-lang/rust/issues/166878>.
// Both solvers suggest boxing when the branches of a return-position
// `impl Trait` have different types.

//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ edition: 2021

fn if_else() -> impl Iterator<Item = i32> {
    if true {
        [1, 2, 3].into_iter().filter(|&x| x < 2)
    } else {
        [1, 2, 3].into_iter().filter(|&x| x > 2)
        //~^ ERROR `if` and `else` have incompatible types
    }
}

fn match_arms(b: bool) -> impl std::fmt::Display {
    match b {
        true => 1u32,
        false => "a",
        //~^ ERROR `match` arms have incompatible types
    }
}

fn main() {}
