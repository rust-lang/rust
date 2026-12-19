//@ check-pass

#![feature(coroutines, stmt_expr_attributes)]

fn foo() {
    let mut a = &3;
    let mut b = #[coroutine]
    static move || {
        let b = 5;
        a = &b;
        yield ();
        let _ = a;
    };
}

fn main() {}
