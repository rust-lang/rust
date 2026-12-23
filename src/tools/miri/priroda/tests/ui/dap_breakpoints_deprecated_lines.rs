//@ compile-flags: --dap
// Deprecated `lines`-only requests are rejected rather than clearing breakpoints;
// omitting `breakpoints` clears the source.

fn main() {
    let value = 1;
    let other = 2;
    let _ = value + other;
}
