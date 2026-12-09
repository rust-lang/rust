#![crate_type="rlib"]

#[optimize(size)] //~ ERROR `#[optimize(size)]` is currently unstable
fn size() {}
