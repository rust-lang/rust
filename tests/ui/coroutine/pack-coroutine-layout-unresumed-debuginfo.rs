//@ edition: 2021
//@ revisions: classic captures_only
//@ [classic] build-pass
//@ [classic] compile-flags: -Z pack-coroutine-layout=classic -C debuginfo=2
//@ [captures_only] build-pass
//@ [captures_only] compile-flags: -Z pack-coroutine-layout=captures-only -C debuginfo=2
//[captures_only]~? WARN `-Z pack-coroutine-layout=captures-only` is not yet implemented and will be ignored

#![crate_type = "lib"]

use std::future::Future;

fn touch<T>(_: &T) {}

async fn zero_upvars() {
    let y = [0u8; 32];
    core::future::pending::<()>().await;
    touch(&y);
}

pub fn make_zero_upvars() -> impl Future<Output = ()> {
    zero_upvars()
}
