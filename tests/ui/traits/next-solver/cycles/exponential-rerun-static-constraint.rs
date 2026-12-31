//@ compile-flags: -Znext-solver
//@ check-pass

// Regression test for #166853.
//
// Normalizing `<T as HasStatic>::Assoc` adds `T: 'static` to the response. That
// constraint is already in the param-env, so it must not stop the response from
// matching the initial provisional result of the coinductive cycle. Otherwise every
// cycle head reruns and the time is exponential in the length of the cycle.
use std::sync::Arc;

pub trait HasStatic: 'static { type Assoc; }
impl<T: 'static> HasStatic for T { type Assoc = (); }

pub struct S0<T: 'static>(pub Arc<S1<T>>);
pub struct S1<T: 'static>(pub Arc<S2<T>>, pub Arc<S0<T>>);
pub struct S2<T: 'static>(pub Arc<S3<T>>, pub Arc<S1<T>>);
pub struct S3<T: 'static>(pub Arc<S4<T>>, pub Arc<S2<T>>);
pub struct S4<T: 'static>(pub Arc<S5<T>>, pub Arc<S3<T>>);
pub struct S5<T: 'static>(pub Arc<S6<T>>, pub Arc<S4<T>>);
pub struct S6<T: 'static>(pub Arc<S7<T>>, pub Arc<S5<T>>);
pub struct S7<T: 'static>(pub <T as HasStatic>::Assoc, pub Arc<S6<T>>);

pub trait Check: Send {}
impl<T: 'static> Check for S0<T> {}

fn main() {}
