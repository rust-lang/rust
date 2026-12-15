//@ revisions: crate_gate scoped
//@ compile-flags: -Znext-solver=globally

// `feature(lifetime_dependent_specialization)` only enables adding `default` to
// associated functions within a trait impl.

#![feature(allow_internal_unstable)]
#![cfg_attr(crate_gate, feature(lifetime_dependent_specialization))]
#![allow(incomplete_features, internal_features)]

#[cfg_attr(scoped, allow_internal_unstable(lifetime_dependent_specialization))]
macro_rules! items {
    () => {
        trait Items { type Ty; const VALUE: (); fn f(); }
        impl Items for () {
            default type Ty = (); //~ ERROR specialization is experimental
            default const VALUE: () = (); //~ ERROR specialization is experimental
            default fn f() {}
        }

        trait Empty {}
        default impl<T> Empty for T {} //~ ERROR specialization is experimental

        struct S;
        impl S {
            default fn f() {} //~ ERROR specialization is experimental
        }
    };
}
items!();

fn main() {}
