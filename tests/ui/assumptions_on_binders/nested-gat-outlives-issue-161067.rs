//@ compile-flags: -Zassumptions-on-binders -Znext-solver=globally
//@ needs-rustc-debug-assertions

// Regression test for #161067. A nested non-rigid alias must be normalized
// before it reaches lexical region solving through `ty_known_to_outlive`.

//~^^^^^^ ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven
//~| ERROR: unable to satisfy constraints because it cannot be proven

struct D;

trait Des {
    type Out<'x, T>;

    fn des<'z>() -> Self::Out<'z, Self::Out<'z, D>>;
}

fn main() {}
