//@ check-pass
//@ compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally

#![feature(test_binder_constraints)]
#![allow(internal_features)]

core::test_binder_constraints! {
    impl {
        // Minimal mode directly discharges constraints proven by the current binder without
        // rewriting either placeholder into a lower universe.
        forall<'a, 'b> where 'b: 'a {
            'b: 'a,
        } expect {}
    }
}

core::test_binder_constraints! {
    impl {
        // Region variables created inside the binder are eliminated transitively before checking
        // whether the resulting constraint is satisfied by the binder's assumptions.
        forall<'a, 'b> where 'b: 'a {
            exists<'x> {
                'b: 'x,
                'x: 'a,
            }
        } expect {}
    }
}

// Minimal mode discharges a type outlives goal when an assumption names the same type. Note that
// this case alone does not pin down whether the constraint was kept whole or destructured, since a
// bare param is its own only component either way; `alias-outlives.rs` covers that.
core::test_binder_constraints! {
    impl<T> {
        forall<'a> where T: 'a {
            predicates T: 'a
        } expect {}
    }
}

fn main() {}
