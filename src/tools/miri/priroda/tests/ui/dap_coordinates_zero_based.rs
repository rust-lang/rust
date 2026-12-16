//@ compile-flags: --dap
// Zero-based lines and columns (`linesStartAt1: false`, `columnsStartAt1: false`).

#[rustfmt::skip]
fn inner() { /*	界😀界é */ let value = 7; let _ = value; }
#[rustfmt::skip]
fn main() { /*	界😀界é */ inner(); }
