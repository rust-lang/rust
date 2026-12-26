//@ build-pass
//@ compile-flags: -Copt-level=2 --crate-type=lib

// Same as `inline-implied-projection-bound.rs`, but for unions.

use std::mem::ManuallyDrop;

pub fn caller<U, P: IntoIterator<IntoIter = U>>(v: U) {
    callee::<P>(v);
}

fn callee<P: IntoIterator>(v: P::IntoIter) {
    std::hint::black_box(S::<P::IntoIter> { f: ManuallyDrop::new(v) });
}

pub union S<X: IntoIterator> {
    f: ManuallyDrop<X::IntoIter>,
}
