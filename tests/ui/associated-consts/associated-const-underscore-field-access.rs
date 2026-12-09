//! Check that anonymous associated constants in inherent impls do not cause
//! an ICE when reporting errors for nonexistent fields.
//!
//! Regression test for <https://github.com/rust-lang/rust/issues/166226>.

#![feature(associated_const_underscore)]
struct A;
impl A {
    const _: () = ();
    fn b(self) {
        self.x
        //~^ ERROR: no field `x` on type `A` [E0609]
    }
}

fn main() {}
