// Parentheses around an expression starting with a const block can be required to match an
// `expr_2021` fragment (which is what `expr` means before the 2024 edition), so removing them would
// break the macro call.
//@ check-pass
//@ edition: 2021
#![warn(unused_parens)]

macro_rules! expr {
    ($e:expr) => {
        $e
    };
}

macro_rules! expr_2021 {
    ($e:expr_2021) => {
        $e
    };
}

macro_rules! call {
    ($e:expr) => {
        std::convert::identity($e)
    };
}

fn main() {
    let _ = expr!((const { 0 }));
    let _ = expr_2021!((const { 0 }));
    let _ = call!((const { 0 }));
    let _ = expr!((const { 1i32 }.abs()));
    let _ = expr!((const { (1, 2) }.0));
    let _ = expr!((const { 0 }..5));

    // These don't start with a const block, so they should still warn.
    let _ = expr!((0)); //~ WARN unnecessary parentheses around assigned value
    let _ = expr!((&const { 0 })); //~ WARN unnecessary parentheses around assigned value
}
