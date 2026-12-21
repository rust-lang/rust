// Demonstrate that gca_const_items changes the behavior for dyn trait aliases
// with non-type associated consts: the associated const must be specified.
// FIXME(gca_const_items): This means `gca_const_items` can't be stabilized (in any currently stable
//     edition) without breaking stable code unless this gets addressed somehow.

//@ revisions: no_gca gca
//@ compile-flags: -Znext-solver=globally
//@ [no_gca] check-pass

#![cfg_attr(gca, feature(gca_const_items, gca_min_const_items))]
#![cfg_attr(gca, expect(incomplete_features))]

type UnsatTraitBound0 = [str]; // `str: Sized` unsatisfied
type UnsatTraitBound1<T = Vec<str>> = T; // `str: Sized` unsatisfied
type UnsatOutlivesBound<'a> = &'static &'a (); // `'a: 'static` unsatisfied

type Diverging = [(); panic!()]; // `panic!()` diverging

type DynIncompat0 = dyn Sized; // `Sized` axiomatically dyn incompatible
// issue: <https://github.com/rust-lang/rust/issues/153731>
type DynIncompat1 = dyn HasAssocConst;
//[gca]~^ ERROR the value of the associated constant `N` in `HasAssocConst` must be specified

trait HasAssocConst {
    const N: usize;
}

fn main() {}
