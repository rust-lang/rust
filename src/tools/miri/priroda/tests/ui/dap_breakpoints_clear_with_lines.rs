//@ compile-flags: --dap
// Empty `breakpoints` alongside `lines` clears breakpoints for the source.
fn hit() {
    let x = 1;
    let _ = x;
}
fn main() {
    hit();
    hit();
}
