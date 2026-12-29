//! Regression test for <https://github.com/rust-lang/rust/issues/122155>.
//! A `;` after the `match` does not help if another arm already has type `()`.

fn first_arm_is_unit() {
    match true {
        true => {}
        _ => {
            foo() //~ ERROR mismatched types
        }
    }
    let _ = ();
}

fn no_arm_is_unit() {
    match 3 {
        4 => 1,
        3 => {
            foo() //~ ERROR mismatched types
        }
        _ => 2,
    }
    let _ = ();
}

fn first_arm_diverges() {
    match true {
        true => return,
        _ => {
            foo() //~ ERROR mismatched types
        }
    }
    let _ = ();
}

fn foo() -> i32 {
    42
}

fn main() {}
