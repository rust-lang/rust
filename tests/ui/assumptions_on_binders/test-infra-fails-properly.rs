//@ compile-flags: -Zassumptions-on-binders -Znext-solver=globally
#![feature(test_binder_constraints)]

trait Trait<'a> {}
struct Struct<'a>(&'a u32);

core::test_binder_constraints! {
    impl<'a, 'b> {
        'a: 'b
        //~^ ERROR higher-ranked lifetime bound could not be satisfied
    }
}

core::test_binder_constraints! {
    impl {
        and {
            forall { }
            //~^ ERROR expected one of
        }
    }
}

core::test_binder_constraints! {
    impl {
        or {
            forall { }
            //~^ ERROR expected one of
        }
    }
}

core::test_binder_constraints! {
    impl<'a> {
        dyn for<'b> Trait<'b>: 'a,
        //~^ ERROR the lhs of a ty outlives must be a placeholder
    }
}

core::test_binder_constraints! {
    impl<'a, T> {
        T: for<'b> Trait<'b>,
        //~^ ERROR expected lifetime, found keyword `for`
    }
}

core::test_binder_constraints! {
    impl<'a> {
        forall<T> where T: 'a {
            //~^ ERROR only lifetime parameters can be used in this context
            //~| ERROR the lhs of a forall where clause must be an alias, placeholder, or lifetime
            T: 'a,
            //~^ ERROR the lhs of a ty outlives must be a placeholder
        }
    }
}

core::test_binder_constraints! {
    impl<'b, 'c: 'b + 'static> {
        forall<'a> where 'b: 'a {
            'c: 'a
        } expect {
            or {
                'c: 'b,
                'b: 'c,
                //~^ ERROR forall expect clause failed
            }
        }
    }
}

core::test_binder_constraints! {
    impl<'a, T> {
        for<> T: 'a
        //~^ ERROR bound type test binder constraint must be alias (it's a AliasTyOutlivesViaEnv)
    }
}

core::test_binder_constraints! {
    impl<'a> {
        forall<'b> where Struct<'a>: 'b {
            //~^ ERROR the lhs of a forall where clause must be an alias, placeholder, or lifetime
            //~| ERROR all implied bounds of clauses must themselves be included in the where clause of a forall
        }
    }
}

core::test_binder_constraints! {
    impl {
        forall<'a> where 'a: 'static {
        } expect {
            ambiguity
            //~^ ERROR forall expect clause failed
        }
    }
}

core::test_binder_constraints! {
    impl {
        forall<'a> where 'a: 'static {
            //~^ ERROR forall expect clause failed
            //~| ERROR unable to satisfy constraints involving placeholders due to unknown implied bounds
            ambiguity
        } expect {
        }
    }
}

core::test_binder_constraints! {
    impl {
        forall<'a> where 'a: 'static {
            //~^ ERROR unable to satisfy constraints involving placeholders due to unknown implied bounds
            ambiguity
        } expect {
            ambiguity
        }
    }
}

core::test_binder_constraints! {
    impl {
        exists<'a> {},
        exists<'a> {},
        //~^ ERROR the name `'a` is already used for a generic parameter in this item's generic parameters
    }
}

trait HasAssoc {
    type Assoc;
}

// FIXME(-Zassumptions-on-binders): this probably shouldn't compile, the exit for the top-level
// `impl` should fail because the constraints asserted in `expect` should fail to prove true. Might
// be https://github.com/rust-lang/project-assumptions-on-binders/issues/26
//
// for<> syntax does direct insert into constraint storage
core::test_binder_constraints! {
    impl<T: HasAssoc> {
        forall<'a> {
        //~^ ERROR: unable to satisfy constraints because it cannot be proven
            for<> T::Assoc: 'a
        } expect {
            or {
                for<'b> T::Assoc: 'b,
                for<> T::Assoc: 'static
            }
        }
    }
}

// FIXME(-Zassumptions-on-binders): this probably shouldn't compile, the exit for the top-level
// `impl` should fail because the constraints asserted in `expect` should fail to prove true. Might
// be https://github.com/rust-lang/project-assumptions-on-binders/issues/26
//
// `predicates` syntax goes through the full clause destructuring and register_obligation pipeline
core::test_binder_constraints! {
    impl<T: HasAssoc> {
        forall<'a> {
        //~^ ERROR: unable to satisfy constraints because it cannot be proven
            predicates T::Assoc: 'a
        } expect {
            or {
                for<'b> T::Assoc: 'b,
                for<> T::Assoc: 'static,
                T: 'static
            }
        }
    }
}

core::test_binder_constraints! {
    impl {
        // needs leaks<'a> syntax
        forall<'a> {},
        'static: 'a,
        //~^ ERROR: use of undeclared lifetime name `'a`
    }
}

fn main() {}
