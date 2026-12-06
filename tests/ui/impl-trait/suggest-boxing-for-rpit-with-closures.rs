//@ edition: 2024
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

// Regression test for <https://github.com/rust-lang/rust/issues/166878>.
// Ensure that incompatible `if`/`else` and `match` branches in an RPIT
// function still suggest boxing into `Box<dyn Trait>` under `-Znext-solver`.

fn numbers_if(even: bool, max: i32) -> impl Iterator<Item = i32> {
    if even {
        (0..=max).filter(|n| n % 2 == 0)
    } else {
        (0..=max).filter(|n| n % 2 != 0)
        //~^ ERROR `if` and `else` have incompatible types
    }
}

fn numbers_match(kind: u8, max: i32) -> impl Iterator<Item = i32> {
    match kind {
        0 => (0..=max).filter(|n| n % 2 == 0),
        _ => (0..=max).filter(|n| n % 2 != 0),
        //~^ ERROR `match` arms have incompatible types
    }
}

fn incompatible_item_no_box(even: bool, max: i32) -> impl Iterator<Item = i32> {
    if even {
        (0..=max).filter(|n| n % 2 == 0)
    } else {
        (0..=max).map(|n| n as u32)
        //~^ ERROR `if` and `else` have incompatible types
    }
}

fn main() {}
