//@ aux-build: inherent_extension.rs
//@ aux-build: inherent_sibling.rs

// If two upstream crates end up having overlapping inherent impl methods, then
// we only want to error when we *use* a method and more than one definition
// applies.

extern crate domain_base;
extern crate inherent_extension;
extern crate inherent_sibling;

fn main() {
    domain_base::Key.added();
    //~^ ERROR multiple applicable items in scope
    domain_base::Generic(3u8).conditional();
    //~^ ERROR multiple applicable items in scope
}
