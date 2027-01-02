//@ compile-flags: --dap
// Mixed coordinate bases (`linesStartAt1: false`, `columnsStartAt1: true`).

#[rustfmt::skip]
fn inner() { /*	界😀界é */ let value = 7; let _ = value; }
#[rustfmt::skip]
fn main() { /*	界😀界é */ inner(); }
