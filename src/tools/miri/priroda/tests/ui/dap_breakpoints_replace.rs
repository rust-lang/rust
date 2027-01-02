//@ compile-flags: --dap
// Replacing a source's breakpoints must move the stop to the new line.

fn main() {
    let a = 1;
    let b = 2;
    let c = 3;
    let _ = a + b + c;
}
