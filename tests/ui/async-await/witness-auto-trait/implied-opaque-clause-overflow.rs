//@ edition: 2024
//@ check-pass
//@ revisions: current next
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver (explicit revisions)

use std::future::Future;
use std::pin::Pin;

pub trait Trait {
    fn method(&self) -> impl Future<Output = ()>;
}

impl<T> Trait for T {
    fn method(&self) -> impl Future<Output = ()> {
        async {}
    }
}

async fn call<T: Trait>(t: &T, again: bool) {
    if again {
        return Box::pin(call(t, false)).await;
    }
    t.method().await
}

pub fn check<'a, T: Sync>(t: &'a T) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
    Box::pin(call(t, true))
}

fn main() {}
