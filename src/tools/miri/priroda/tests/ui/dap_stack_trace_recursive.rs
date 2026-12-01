//@ compile-flags: --dap
// Repeated function names retain distinct frame IDs; scope lookup follows the current stack.
fn recur(depth: u8) {
    if depth == 0 {
        let leaf = 7;
        let _ = leaf;
    } else {
        recur(depth - 1);
    }
}

fn main() {
    recur(2);
}
