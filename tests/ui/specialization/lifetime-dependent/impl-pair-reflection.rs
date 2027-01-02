//@ revisions: keep after_static static_arg
//@ check-pass
//@ aux-build: semver_parent.rs
//@ compile-flags: -Znext-solver=globally

// `try_as_dyn` fails when there are lifetime constraints, and we require that
// even for the inner trait refs of the `MaySpec` bounds on an impl.

#![feature(try_as_dyn)]

extern crate semver_parent;
use semver_parent::Read;
use std::any::try_as_dyn;

trait View {}
// Read requires Sized. Only the blanket impl below requires Read.
impl<T: Read> View for T {}

#[cfg(not(static_arg))]
const _: () = {
    // With a child, the base requires MaySpec(T: Keep). We can rule out
    // u8: Keep and prove u16: Keep through a fully generic impl.
    assert!(try_as_dyn::<_, dyn View>(&0u8).is_some());
    assert!(try_as_dyn::<_, dyn View>(&0u16).is_some());

    // Reflection skips the impl for &'static u8. It still prevents ruling out
    // Keep for the erased reference, so neither Read impl can justify a cast.
    let local = 0u8;
    let borrowed = &local;
    #[cfg(not(after_static))]
    assert!(try_as_dyn::<_, dyn View>(&borrowed).is_some());
    #[cfg(after_static)]
    assert!(try_as_dyn::<_, dyn View>(&borrowed).is_none());
};

// Here 'static appears in the bound itself. Both the child's From bound and
// the base's inferred MaySpec fail the same fully-generic check.
#[cfg(static_arg)]
const _: () = assert!(try_as_dyn::<_, dyn View>(&0u8).is_none());

fn main() {
    // Ordinary selection can prove u8: Read in all revisions.
    let _: &dyn View = &0u8;
}
