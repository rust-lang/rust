//@ build-pass
//@ compile-flags: -Znext-solver=globally -Zunpretty=hir-tree -o -
//@ check-stdout
//@ dont-check-compiler-stdout
#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

trait Keep<'a> {}

macro_rules! guarded {
    () => {
        fn guarded<'a, T, U>()
        where
            #[rustc_may_spec] T: Keep<'a>,
            U: Clone + Copy,
        {}
    };
}
guarded!();

fn main() {}

//~? RAW kind: MaySpec(
//~? RAW kind: BoundPredicate(
