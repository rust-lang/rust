//@ check-pass
//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

trait Printable {}
impl<T> Printable for T
where
    (T,):, // Require the tuple to be well-formed.
    T: std::fmt::Display,
{}

fn bounded<T>(_: T) where #[rustc_may_spec] T: Printable {}

fn main() {
    // The function item has no Display impl. Checking the blanket impl for Printable also
    // checks the function item's own marker, which holds because u8 implements Display.
    bounded(bounded::<u8>);
}
