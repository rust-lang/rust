//@ compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally
//@ normalize-stderr: "\n\n$" -> "\n"

#![feature(test_binder_constraints)]
#![allow(internal_features)]

core::test_binder_constraints! {
    impl<'a, 'b> {
        forall<'w> where 'b: 'w {
            //~^ ERROR higher-ranked lifetime bound could not be satisfied
            'b: 'w,
            'a: 'b,
        } expect {
            'a: 'b,
        }
    }
}

// Unsatisfied constraints involving a placeholder from the binder propagate to the root instead
// of being rewritten into lower universes or eagerly rejected as `false`.
core::test_binder_constraints! {
    impl<'a, 'b> {
        forall<'w> where 'b: 'w {
            //~^ ERROR higher-ranked lifetime bound could not be satisfied
            'a: 'w,
        }
    }
}

// Region variables still referenced by a retained type-outlives constraint must keep their
// region bounds so root region checking still enforces them.
core::test_binder_constraints! {
    impl<'a, 'b, T: 'b> {
        forall<'w> {
            //~^ ERROR the parameter type `T` may not live long enough
            exists<'x> {
                T: 'x,
                'x: 'a,
            }
        }
    }
}

fn main() {}
