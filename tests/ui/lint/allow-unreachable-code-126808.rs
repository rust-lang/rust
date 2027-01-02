// Regression test for issue #126808
// `#[allow(unreachable_code)]` on a block statement must be respected.

//@ check-pass

#![deny(unreachable_code)]

fn foo() {}

fn followed_by_stmt() {
    panic!();
    #[allow(unreachable_code)]
    {
        foo();
    }
    #[allow(unreachable_code)]
    foo();
}

fn followed_by_semicolon() {
    panic!();
    #[allow(unreachable_code)]
    {
        foo();
    };
}

fn at_end_of_fn() {
    panic!();
    #[allow(unreachable_code)]
    {
        foo();
    }
}

fn main() {}
