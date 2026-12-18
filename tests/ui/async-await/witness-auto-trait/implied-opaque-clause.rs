//@ edition: 2024
//@ check-pass
//@ revisions: current next
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver (explicit revisions)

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
