// Validity makes this fail at the wrong place.
//@compile-flags: -Zmiri-disable-validation
use std::mem;

// This enum has untagged variant idx 1, with niche_variants being 0..=2
// and niche_start being -3.
// That means the untagged variants is in the niche variant range!
// However, using the corresponding value (-3+1 = -2) is not a valid encoding of this variant.
#[derive(Copy, Clone, PartialEq)]
enum Foo {
    Var1,       // Tag -3
    Var2(bool), // Untagged (so tag -2 is unused)
    Var3,       // Tag -1
}

fn main() {
    unsafe {
        assert!(Foo::Var2(false) == mem::transmute(0_i8));
        assert!(Foo::Var2(true) == mem::transmute(1_i8));
        assert!(Foo::Var1 == mem::transmute(-3_i8));
        assert!(Foo::Var3 == mem::transmute(-1_i8));

        let invalid: *const Foo = mem::transmute(&-2_i8);
        assert!(matches!(*invalid, Foo::Var2(_)));
        //~^ ERROR: invalid tag
    }
}
