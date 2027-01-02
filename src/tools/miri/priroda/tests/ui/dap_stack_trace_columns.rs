//@ compile-flags: --dap
// DAP columns count UTF-16 units: a tab is one unit and an emoji is two, unlike
// terminal display widths, and a combining mark adds a unit of its own.
#[rustfmt::skip]
fn inner() { /*	界😀界é */ let value = 7; let _ = value; }
#[rustfmt::skip]
fn main() { /*	界😀界é */ inner(); }
