//! Regression test for <https://github.com/rust-lang/rust/issues/167502>.
//! Reporting the ambiguity used to unify the closure's upvars
// with a where-clause candidate and ICE.

struct AndThen<A, B, T: Send> {
    state: (A, B, F), //~ ERROR: cannot find type `F` in this scope
}

trait Future: Sized {
    type Item;

    fn and_then<F, B>(self, f: F) -> AndThen<Self, B, F>
    //~^ ERROR: `F` cannot be sent between threads safely
    where
        F: FnOnce(Self::Item) -> B,
    {
        unimplemented!()
    }
}

struct Request<T>(T);

impl<T> Future for Request<T> {
    type Item = T;
}

fn handle<T>(foo: Request<()>, bar: Request<T>)
where
    Request<T>: Send,
{
    let _future = foo.and_then(move |_| bar.and_then(move |inner| inner));
    //~^ ERROR: type annotations needed
}

fn main() {}
