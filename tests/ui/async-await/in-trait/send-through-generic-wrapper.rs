//! Regression test for <https://github.com/rust-lang/rust/issues/167796>.

//@ check-pass
//@ edition: 2024

trait Resolve {
    async fn resolve(&self);
}
impl<S> Resolve for Wrap<S> {
    async fn resolve(&self) {}
}

struct Wrap<S>(S);

fn get_via<T: Resolve>(this: &T) -> impl Sized {
    async { this.resolve().await }
}
fn get<S: Sync>(this: &Wrap<S>) -> impl Send {
    get_via(this)
}

fn main() {}
