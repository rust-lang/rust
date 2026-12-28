#![allow(incomplete_features)]
#![feature(const_trait_impl, const_try, try_trait_v2)]

use std::ops::FromResidual;

<<<<<<< HEAD
const impl<T> FromResidual for T {
    //~^ ERROR type parameter `T` must be used as an argument to some local type
=======
impl<T> const FromResidual for T {
    //~^ type parameter `T` must be used as the argument to some local type
>>>>>>> 79c9083b0dc (Orphanck: Reject uncovered opaque types)
    fn from_residual(t: T) -> _ {
        //~^ ERROR the placeholder `_` is not allowed
        t
    }
}

fn main() {}
