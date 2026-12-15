//@ revisions: lifetime combined fail
//@[lifetime] run-pass
//@[combined] run-pass
//@ compile-flags: -Znext-solver=globally

// For a specialized impl, we must add its extra bounds to the parent as MaySpec
// clauses. In order to ensure that the bounds can be translated into the parent,
// we have some restrictions on params of the child.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![cfg_attr(combined, feature(min_specialization))]
#![allow(dead_code, incomplete_features)]

trait KeepAt<'a, A, const N: usize> {}
impl<'a> KeepAt<'a, u16, 3> for u8 {}
trait SharedAt<'a> {}
impl SharedAt<'_> for u8 {}
trait Write<A>: Sized {
    fn write(&mut self) -> bool;
    fn enabled() -> bool;
}
impl<'y, 'b, const N: usize, B, U: Copy + SharedAt<'y> + KeepAt<'b, B, N>>
    Write<(&'b B, [B; N])> for U
{
    fn write(&mut self) -> bool { true }
    fn enabled() -> bool { true }
}
impl<'a, 'x, T: Copy + SharedAt<'x>, A, const M: usize> Write<(&'a A, [A; M])> for T {
    default fn write(&mut self) -> bool { false }
    default fn enabled() -> bool { false }
}

fn forward_write<'a, 'x, T: Copy + SharedAt<'x>, A: 'a, const M: usize>() -> bool
where
    #[rustc_may_spec] T: KeepAt<'a, A, M>,
{
    <T as Write<(&'a A, [A; M])>>::enabled()
}

#[cfg(fail)]
fn missing_write<'a, 'x, T: Copy + SharedAt<'x>, A: 'a, const M: usize>() -> bool {
    <T as Write<(&'a A, [A; M])>>::enabled()
    //[fail]~^ ERROR type annotations needed
}

trait DuplicateFirst: Sized { fn duplicate_first(&mut self); }
impl<T> DuplicateFirst for Vec<T> {
    default fn duplicate_first(&mut self) {
        fn needs_decision<U>() where #[rustc_may_spec] U: Copy {}
        needs_decision::<T>(); // The parent can forward its own inferred clause.
    }
}
impl<T: Copy> DuplicateFirst for Vec<T> {
    fn duplicate_first(&mut self) {
        if let Some(&first) = self.first() { self.push(first); }
    }
}

trait CopyIterator: Sized { fn is_copy(&self) -> bool; }
impl<I: Iterator<Item = T>, T> CopyIterator for I {
    default fn is_copy(&self) -> bool { false }
}
impl<U, J: Iterator<Item = U> + Copy> CopyIterator for J {
    fn is_copy(&self) -> bool { true }
}

#[derive(Clone, Copy)]
struct CopyIter;
impl Iterator for CopyIter {
    type Item = u8;
    fn next(&mut self) -> Option<u8> { None }
}

trait Nested: Sized { fn depth() -> usize; }
impl<T> Nested for Vec<T> { default fn depth() -> usize { 1 } }
impl<T: Nested> Nested for Vec<T> { fn depth() -> usize { 2 } }

fn main() {
    assert!(forward_write::<u8, u16, 3>());
    assert!(!forward_write::<u8, u16, 4>());
    let mut value = 0u8;
    assert!(<u8 as Write<(&u16, [u16; 3])>>::write(&mut value));
    assert!(!<u8 as Write<(&u16, [u16; 4])>>::write(&mut value));

    let mut values = vec![1u8];
    values.duplicate_first();
    assert_eq!(values, [1, 1]);
    let mut strings = vec![String::new()];
    strings.duplicate_first();
    assert_eq!(strings.len(), 1);

    assert!(CopyIter.is_copy());
    assert!(!vec![1u8].into_iter().is_copy());
    assert_eq!(Vec::<u8>::depth(), 1);
    assert_eq!(Vec::<Vec<u8>>::depth(), 2);
}
