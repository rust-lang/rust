//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ [old] compile-flags: -Znext-solver=coherence
//@ [next] compile-flags: -Znext-solver
#![expect(incomplete_features)]
#![feature(field_projections)]

use std::field::{Field, field_of};
use std::fmt::Debug;

pub struct MyDST {
    count: usize,
    last: dyn Debug,
}

pub struct Generic<T: ?Sized> {
    count: usize,
    last: T,
}

fn generic<T: ?Sized>() {
    impls_field::<field_of!(Generic<T>, count)>(); //[next]~ ERROR: the size for values of type `T` cannot be known at compilation time [E0277]
    //[old]~^ ERROR: the trait bound `field_of!(Generic<T>, count): Field` is not satisfied [E0277]
    impls_field::<field_of!(Generic<T>, last)>(); //[next]~ ERROR: the size for values of type `T` cannot be known at compilation time [E0277]
    //[old]~^ ERROR: the trait bound `field_of!(Generic<T>, last): Field` is not satisfied [E0277]
}

fn ok<T>() {
    impls_field::<field_of!(Generic<T>, count)>();
    impls_field::<field_of!(Generic<T>, last)>();
}

fn main() {
    impls_field::<field_of!(MyDST, count)>(); //[next]~ ERROR: the size for values of type `(dyn Debug + 'static)` cannot be known at compilation time [E0277]
    //[old]~^ ERROR: the trait bound `field_of!(MyDST, count): Field` is not satisfied [E0277]
    impls_field::<field_of!(MyDST, last)>(); //[next]~ ERROR: the size for values of type `(dyn Debug + 'static)` cannot be known at compilation time [E0277]
    //[old]~^ ERROR: the trait bound `field_of!(MyDST, last): Field` is not satisfied [E0277]
}

fn impls_field<F: Field>() {}
