//@ compile-flags: --dap
// A rejected replacement must leave the source's previous breakpoints active.

fn main() {
    let a = 1;
    let b = 2;
    let c = 3;
    let _ = a + b + c;
}
