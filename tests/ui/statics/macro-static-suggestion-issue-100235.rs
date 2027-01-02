//@ aux-build: static_in_macro.rs

// Don't suggest replacing `static` with `let` inside an external macro's definition.
extern crate static_in_macro;

fn main() {
    let value = 1;
    static_in_macro::define_static!(value);
    //~^ ERROR attempt to use a non-constant value in a constant
}
