//@ edition: 2021
//@ revisions: classic captures_only
//@ [classic] build-pass
//@ [classic] compile-flags: -Z pack-coroutine-layout=classic
//@ [captures_only] build-fail
//@ [captures_only] failure-status: 101
//@ [captures_only] dont-check-compiler-stderr
//@ [captures_only] known-bug: unknown
//@ [captures_only] compile-flags: -Z pack-coroutine-layout=captures-only

#![crate_type = "lib"]

use std::future::Future;

async fn one_byte_upvar(x: u8) -> u8 {
    x
}

pub fn make_one_byte_upvar(x: u8) -> impl Future<Output = u8> {
    one_byte_upvar(x)
}
