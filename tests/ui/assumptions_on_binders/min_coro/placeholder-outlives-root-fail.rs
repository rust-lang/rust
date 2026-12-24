//@ compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally

#![feature(test_binder_constraints, non_lifetime_binders)]
#![allow(internal_features)]

// Unsatisfied type-param outlives at the root uses `TypeOutlives` verification diagnostics.
core::test_binder_constraints! {
    impl<'a, T> {
        predicates T: 'a
        //~^ ERROR the parameter type `T` may not live long enough
    }
}

// Multiple bounds that do not outlive `'c` must still fail verification.
core::test_binder_constraints! {
    impl<'a, 'b, 'c, T: 'a + 'b> {
        predicates T: 'c
        //~^ ERROR the parameter type `T` may not live long enough
    }
}

// A placeholder type escaping a `forall` binder must be verified via `placeholder_ty_must_outlive`.
core::test_binder_constraints! {
    impl<'a> {
        forall<T> {
            //~^ ERROR the placeholder type `T` may not live long enough
            T: 'a
        }
    }
}

fn require_outlives<'a, T: 'a>() {}

// Borrowck must still reject `T: 'a` when `'a` is an external region and `T` has no bound.
fn borrowck_missing_bound<'a, T>() {
    require_outlives::<'a, T>();
    //~^ ERROR the parameter type `T` may not live long enough
}

fn main() {}
