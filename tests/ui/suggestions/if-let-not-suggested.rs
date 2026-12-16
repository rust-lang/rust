//@ forbid-output: consider adding `let`
fn main() {
    let x = Some(0u32);
    let y;
    if if false { Some(y) = x } else { true } {};
    //~^ ERROR: mismatched types
}
