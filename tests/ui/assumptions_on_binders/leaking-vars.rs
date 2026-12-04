//@ compile-flags: -Zassumptions-on-binders -Znext-solver=globally

#![feature(test_binder_constraints)]

core::test_binder_constraints! {
    impl {
        forall<'a, 'b> {
            forall<'c> {
                exists<'d> {
                    'c: 'd,
                }
            } expect {},
            // no error
            // 'a: 'd,
        } expect {}
    }
}

core::test_binder_constraints! {
    impl {
        forall<'a, 'b> {
            forall<'c> leaks<'d> {
                //~^ ERROR forall evaluated to false
                exists<'d> {
                    'c: 'd,
                }
            } expect {},
            'a: 'd,
        } expect {}
    }
}

fn main() {}
