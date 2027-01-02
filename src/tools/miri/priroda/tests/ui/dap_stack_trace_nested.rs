//@ compile-flags: --dap
// Reports nested user frames innermost-first and scopes only for the top frame.
fn inner() {
    let leaf = 7;
    let _ = leaf;
}

fn outer() {
    inner();
    let after = 8;
    let _ = after;
}

fn main() {
    outer();
    let done = 9;
    let _ = done;
}
