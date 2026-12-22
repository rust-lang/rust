//@ dont-require-annotations: HELP
fn main() {
    let v = {
        2; //~ HELP: remove this `;`
    };
    if let 42 = v {} //~ ERROR: mismatched types
    // FIXME: the following should also point at `v` and suggest removal of the `;` (#55076).
    assert!(42 == v); //~ ERROR: can't compare
}
