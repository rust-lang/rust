//@ build-pass
//@ compile-flags: -Copt-level=2 --crate-type=lib

pub fn caller<U, P: IntoIterator<IntoIter = U>>(v: U) {
    callee::<P>(v);
}

fn callee<P: IntoIterator>(v: P::IntoIter) {
    S::<P::IntoIter>(v);
}

pub struct S<X: IntoIterator>(X::IntoIter);
