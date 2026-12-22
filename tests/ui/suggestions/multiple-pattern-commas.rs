//@ run-rustfix
//@ rustfix-only-machine-applicable
// Replace every top-level comma with `|`, preserving commas inside tuple patterns.
// (The "...or try adding an arm" suggestion is also emitted here now, but it's
// `MaybeIncorrect`, so it's excluded from the rustfix pass this test checks.)

fn matches_pair(pair: (u8, u8)) -> bool {
    match pair {
        (0, 1), (2, 3), (4, 5) => true,
        //~^ ERROR unexpected `,` in pattern
        _ => false,
    }
}

fn main() {
    assert!(matches_pair((0, 1)));
    assert!(!matches_pair((0, 5)));
}
