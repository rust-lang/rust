// Demonstrate that normally we don't use object lifetime defaulting for assoc consts in bodies.
// OLD'ing is more restrictive than inference and would result in this code getting rejected.
// FIXME(gca_const_items): This means `gca_const_items` can't be stabilized (in any currently stable
//     edition) without breaking stable code (assuming GCI has been stabilized already) unless we
//     ceased to use OLD'in bodies (needs FCP) (WIP PR #155020).
//@ revisions: default gca
//@[default] check-pass
//@[gca] compile-flags: -Znext-solver
#![cfg_attr(gca, feature(gca_min_const_items, gca_const_items))]
#![feature(generic_const_items)]

trait Trait { const K<'a, T: ?Sized + 'a>: Option<Box<T>>; }
impl Trait for () { const K<'a, T: ?Sized + 'a>: Option<Box<T>> = None; }

fn f<'r>() {
    let _: Option<Box<dyn Bound + 'static>> = <() as Trait>::K::<'r, dyn Bound>;
    //[gca]~^ ERROR lifetime may not live long enough
}

const K<'a, T: ?Sized + 'a>: Option<Box<T>> = None;

fn g<'r>() {
    let _: Option<Box<dyn Bound + 'static>> = K::<'r, dyn Bound>;
    //[gca]~^ ERROR lifetime may not live long enough
}

trait Bound {}

fn main() {}
