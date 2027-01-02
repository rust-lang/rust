//@ aux-build: static_in_macro.rs

extern crate static_in_macro;
use static_in_macro::wrap;

fn main() {
    let value = 1;

    // One edit to VALUE fixes both expansions.
    wrap!(wrap!(value));
    //~^ ERROR attempt to use a non-constant value in a constant

    // Changing OUTER to `let` still leaves VALUE inside a static.
    wrap!(nested, value);
    //~^ ERROR attempt to use a non-constant value in a constant
}

fn array_length(len: usize) {
    // The repeat count must be constant even if BYTES is a local binding.
    const BYTES: [u8; 4] = [0; len];
    //~^ ERROR attempt to use a non-constant value in a constant
}
