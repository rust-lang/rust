// Shows `bt` on a nested call chain: `main` -> `outer` -> `inner`.
// Keep the breakpoint line in the `.stdin` file in sync with this file.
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
