//@ check-pass

#![feature(coroutines, stmt_expr_attributes)]

fn foo(x: &i32) {
    // The by-value capture is owned by the coroutine, so this assignment
    // stores a reference only in its own local state.
    let mut a = &3;
    let mut b = #[coroutine]
    move || {
        yield ();
        let b = 5;
        a = &b;
        let _ = a;
    };
}

fn main() {}
