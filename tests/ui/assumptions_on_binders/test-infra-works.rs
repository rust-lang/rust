//@ check-pass
//@ revisions: assumptions min_coroutines
//@[assumptions] compile-flags: -Zassumptions-on-binders -Znext-solver=globally
//@[min_coroutines] compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally

#![feature(test_binder_constraints, non_lifetime_binders)]
#![expect(incomplete_features)]

core::test_binder_constraints! {
    impl<'a: 'b, 'b> {
        'a: 'b
    }
}

core::test_binder_constraints! {
    impl<'a: 'b, 'b> {
        'a: 'b,
        forall { }
    }
}

// FIXME(-Zassumptions-on-binders): this should be `impl<'b, 'c: 'b>`, not
// `impl<'b, 'c: 'b + 'static>`, but OR isn't actually implemented yet
#[cfg(assumptions)]
core::test_binder_constraints! {
    impl<'b, 'c: 'b + 'static> {
        forall<'a> where 'b: 'a {
            'c: 'a
        } expect {
            or {
                'c: 'b,
                'c: 'static,
            }
        }
    }
}

core::test_binder_constraints! {
    impl<'a, T: 'a> {
        T: 'a,
        forall<T2> where T2: 'a {
            T2: 'a,
        }
    }
}

trait Trait {
    type Assoc;
}

core::test_binder_constraints! {
    impl<TParam: Trait> {
        forall<'a> where TParam: 'a { },
        forall<'b> where TParam::Assoc: 'b { },
        forall<'c, T> where T: 'c { },
    }
}

core::test_binder_constraints! {
    impl {
        forall<'a> {},
        // leaking 'a
        'static: 'a,
    }
}

#[cfg(min_coroutines)]
core::test_binder_constraints! {
    impl {
        // Minimal mode directly discharges constraints proven by the current binder without
        // rewriting either placeholder into a lower universe.
        forall<'a, 'b> where 'b: 'a {
            'b: 'a,
        } expect {}
    }
}

#[cfg(min_coroutines)]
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
// bare param is its own only component either way; `min-coroutines-alias-outlives.rs` covers that.
#[cfg(min_coroutines)]
core::test_binder_constraints! {
    impl<T> {
        forall<'a> where T: 'a {
            predicates T: 'a
        } expect {}
    }
}

fn main() {}
