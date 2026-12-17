//@ check-pass
//@ compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally

#![feature(test_binder_constraints)]
#![allow(internal_features)]

// Multiple bounds on a type parameter must be verified via `TypeOutlives` (`VerifyBound::AnyBound`)
// rather than destructured into an `OR` constraint (which previously required all bounds to hold).
core::test_binder_constraints! {
    impl<'a, 'b, T: 'a + 'b> {
        predicates T: 'a
    }
}

core::test_binder_constraints! {
    impl<'a, 'b, T: 'a + 'b> {
        T: 'a
    }
}

// An unconstrained region variable can be satisfied by `'empty` (`VerifyBound::IsEmpty`)
// even when `T` has no explicit outlives bounds.
core::test_binder_constraints! {
    impl<T> {
        exists<'x> {
            T: 'x
        }
    }
}

// Higher-ranked `for<'a> T: 'a` bounds satisfy any outlives requirement.
core::test_binder_constraints! {
    impl<'b, T> where for<'a> T: 'a {
        predicates T: 'b
    }
}

// `T: 'static` satisfies an outlives requirement on a binder placeholder at the root.
core::test_binder_constraints! {
    impl<T: 'static> {
        forall<'w> {
            T: 'w
        }
    }
}

fn require_outlives<'a, T: 'a>(_: &'a T) {}

// Implied bounds from the signature and borrowck's implicit function-body region bound
// must both work through `TypeOutlives` without producing `OR` constraints.
fn implied_bound<'a, T>(x: &'a T) {
    require_outlives::<'a, T>(x);
}

fn multi_bound<'a, 'b, T: 'a + 'b>(x: &'a T) {
    require_outlives::<'a, T>(x);
}

fn borrowck_implicit_body_bound<T>() {
    struct Wrap<'a, U: 'a>(&'a U);
    let _w: Option<Wrap<'_, T>> = None;
}

fn main() {}
