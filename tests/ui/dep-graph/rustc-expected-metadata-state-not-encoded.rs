//@ incremental
//@ revisions: bin cdylib staticlib
//@ [bin] check-fail
//@ [cdylib] check-fail
//@ [staticlib] check-fail
//@ compile-flags: -Zquery-dep-graph
//@ [bin] compile-flags: --crate-type=bin
//@ [cdylib] compile-flags: --crate-type=cdylib
//@ [cdylib] needs-crate-type: cdylib
//@ [staticlib] compile-flags: --crate-type=staticlib
//@ [staticlib] needs-crate-type: staticlib

#![feature(rustc_attrs)]
#![rustc_expected_metadata_state(cfg = "bin", state = "reused")]
//[bin]~^ ERROR this session did not encode metadata
#![rustc_expected_metadata_state(cfg = "cdylib", state = "changed")]
//[cdylib]~^ ERROR this session did not encode metadata
#![rustc_expected_metadata_state(cfg = "staticlib", state = "discarded")]
//[staticlib]~^ ERROR this session did not encode metadata

#[allow(dead_code)]
fn main() {}
