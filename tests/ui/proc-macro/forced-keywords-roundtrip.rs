// We want to ensure that forced keywords survive the translation between
// libproc_macro's and rustc's `TokenStream`.

//@ revisions: pass fail
//@[pass] check-pass
//@ proc-macro: forced-keywords-roundtrip.rs
#![feature(forced_keywords)]
#![cfg_attr(pass, feature(internal_syntax, core_intrinsics))]

forced_keywords_roundtrip::perform!();
//[fail]~^ ERROR expected identifier, found `k#branded`

fn main() {}
