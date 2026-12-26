//@ revisions: blanket keep before_static after_static
//@[blanket] check-pass
//@[before_static] check-pass
//@ aux-build: semver_parent.rs
//@ compile-flags: -Znext-solver=globally

// Adding a new lifetime-dependent impl also adds the requirement for the parent
// to add the extra bounds on that impl. And further, this decidability is
// required even if we don't actually dispatch the specialized functions. Because
// of this, adding a specialization to an existing trait can have additional
// requires that cause existing uses stop compiling.

extern crate semver_parent;
use semver_parent::Read;

// Adding the child to the blanket impl makes the parent require a decision.
// Returning an opaque reader needs a proof of Read even though it calls no method.
#[cfg(any(blanket, keep))]
pub fn into_reader<T>(x: T) -> impl Read {
    //[keep]~^ ERROR cannot satisfy `#[rustc_may_spec] T: semver_parent::Keep`
    x
}

// An existing Read bound suffices for dispatch in every version.
fn read<T: Read>(x: T) -> u8 { x.read() }

// Both versions already specialize on Keep. Initially only u16 implements Keep,
// so &'a u8 always uses the base. Adding just the private impl for &'static u8
// makes this proof require 'a: 'static.
#[cfg(any(before_static, after_static))]
pub fn borrowed<'a>(x: &'a u8) -> u8 {
    read(x)
    //[after_static]~^ ERROR borrowed data escapes outside of function
}

fn main() {
    read(0u8);
    read(0u16);
    read(&0u8);
}
