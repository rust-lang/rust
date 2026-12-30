// Ensure we can successfully parse expressions with trailing blocks that are followed by another
// block (either a standalone one in stmt expr ctxts or as part of another expression with a
// trailing lbock).
//
// It's easy to accidentally reject these when aiming to improve diagnostics for "struct literals"
// in conditions (which are Expression_NoStructExpressions).

//@ check-pass

// <https://github.com/rust-lang/rust/pull/162295#discussion_r3934388486>:

fn scope(cond: bool, unit: ()) {
    if cond {
        unit
    }

    {
        dbg!();
    }
}

#[cfg(false)]
fn realm() {
    if value == Struct { field } {
        dbg!();
    }
}

// issue: <https://github.com/rust-lang/rust/issues/168387>

fn domain(cond: bool, unit: ()) {
    match if cond {
        unit
    } {
        () => {}
    }
}

fn place(cond: bool, unit: ()) {
    if let false = cond {
        unit
    }
    {}
}

#[cfg(false)]
fn locus() {
    if if x { y } {}
    while while x { y } {}
    if while x { y } {}
}

fn main() {}
