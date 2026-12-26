//@ build-pass
//@ compile-flags: -Copt-level=2 --crate-type=lib

// This used to ICE because `<U as IntoIterator>::IntoIter` fails to normalize in `caller`.
// `U: IntoIterator` is only implied by `P::IntoIter = U`, so it is not in `caller`'s param env.

pub fn caller<U, P: IntoIterator<IntoIter = U>>(v: U) {
    callee::<P>(v);
}

fn callee<P: IntoIterator>(v: P::IntoIter) {
    S::<P::IntoIter>(v);
}

pub struct S<X: IntoIterator>(X::IntoIter);
