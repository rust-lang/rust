//@ aux-build: generic_in_macro.rs

// Don't suggest adding a generic parameter inside an external macro's definition.
extern crate generic_in_macro;

fn outer<const N: usize>() {
    generic_in_macro::define_fn!(N);
    //~^ ERROR can't use generic parameters from outer item
}

fn main() {}
