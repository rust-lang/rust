// This test previously tried to use a tainted `EvalCtxt` when emitting
// an error during coherence.
#![feature(specialization)]

trait Iterate<'a> {
    type Ty: Valid;
}
impl<'a, T> Iterate<'a> for T
where
    T: Check,
{
    default type Ty = ();
    //~^ ERROR the trait bound `(): Valid` is not satisfied
}

trait Check {}
impl<'a, T> Eq for T where <T as Iterate<'a>>::Ty: Valid {}
<<<<<<< HEAD
//~^ ERROR type parameter `T` must be used as an argument to some local type
=======
//~^ ERROR type parameter `T` must be used as the argument to some local type
>>>>>>> 79c9083b0dc (Orphanck: Reject uncovered opaque types)

trait Valid {}

fn main() {}
