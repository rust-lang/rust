//@ compile-flags: --dap
// A rejected request must not leave earlier breakpoints from the same request active.

fn main() {
    let value = 1;
    let other = 2;
    let _ = value + other;
}
