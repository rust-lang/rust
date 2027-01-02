// Demonstrate that on stable we don't use object lifetime defaulting for assoc consts in bodies.
// OLD'ing is more restrictive than inference and would result in this code getting rejected.
// FIXME(gca_const_items): This means `gca_const_items` can't be stabilized (in any currently stable
//     edition) without breaking stable code unless we ceased to use OLD'in bodies (needs FCP)
//     (WIP PR #155020).
//@ revisions: default gca
//@[default] check-pass
//@[gca] compile-flags: -Znext-solver
#![cfg_attr(default, forbid(unstable_features))]
#![cfg_attr(gca, feature(gca_min_const_items, gca_const_items))]

trait Trait0<'a, T: ?Sized + 'a> { const K: usize; }

impl Trait0<'_, dyn Bound + 'static> for () { const K: usize = 0; }

fn f<'r>()
{
    <() as Trait0<'r, dyn Bound>>::K; //[gca]~ ERROR lifetime may not live long enough
}

trait Bound {}

fn main() {}
