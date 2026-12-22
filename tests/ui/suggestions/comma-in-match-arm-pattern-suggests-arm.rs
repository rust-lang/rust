// A stray `,` where a match arm's `=>` was meant to go should also be suggested
// as a missing arm, alongside the existing tuple/alternation suggestions.
// https://github.com/rust-lang/rust/issues/159686

fn matches(d: Option<u32>) {
    match d {
        Some(d) => {}
        None,
        //~^ ERROR unexpected `,` in pattern
    }
}

fn main() {
    matches(None);
}
