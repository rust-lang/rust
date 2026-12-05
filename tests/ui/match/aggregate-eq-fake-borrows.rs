//! Regression test for <https://github.com/rust-lang/rust/issues/167033>: when comparing against
//! a constant in aggregate, we should deeply fake-borrow the tested place, as its sub-places are
//! effectively being compared as well.
//@ compile-flags: --crate-type=lib

const A: [bool; 4] = [true, true, true, true];
const B: [bool; 4] = [false, true, true, true];

fn f(mut x: [bool; 4]) -> u32 {
    match x {
        A if {
            let [ref mut first, ..] = x;
            //~^ ERROR: cannot borrow `x[..]` as mutable because it is also borrowed as immutable
            *first = false; // x would now be B
            false
        } => 1,
        // exhaustively match with branches that would fail to be taken
        B => 2,
        [_, false, _, _] => 3,
        [_, true, false, _] => 4,
        [_, true, true, false] => 5,
        A => 6,
    }
}
