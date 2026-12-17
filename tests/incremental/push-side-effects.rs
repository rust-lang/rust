// Expected lints are side effects of queries. If push mode finds a whole part of the dep graph
// unchanged, they must still be replayed before unfulfilled expectations are reported.

//@ revisions: bpass1 bpass2 bpass3
//@ ignore-backends: gcc

#![deny(unfulfilled_lint_expectations)]
#![crate_type = "rlib"]

pub mod a {
    pub fn f(x: f32) -> bool {
        #[expect(invalid_nan_comparisons)]
        let r = x == f32::NAN;
        r
    }
}
