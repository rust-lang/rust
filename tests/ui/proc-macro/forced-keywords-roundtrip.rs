// We want to ensure that forced keywords survive the translation between
// libproc_macro's and rustc's `TokenStream`.

//@ revisions: pass fail
//@[pass] check-pass
//@ proc-macro: forced-keywords-roundtrip.rs
#![feature(forced_keywords)]
#![cfg_attr(pass, feature(internal_syntax, core_intrinsics))]

// Expands to (Rust >=2021) `const _: usize = k#offset_of((Box<()>,), 0);`.
//
// Meaning if we failed to translate the fact that `offset_of` is a forced keyword, the snippet
// would lead to a syntax error here since the RHS would get parsed as a call to a function named
// `offset_of` but function argument `(Box<()>,)` is not a valid expression (it's a type).
#[cfg(pass)]
forced_keywords_roundtrip::expand_to_known_syntax!(); // OK!

// Expands to (Rust >=2021) `fn k#unknown_keyword() {}`.
//
// Meaning if we failed to translate the fact that `unknown_keyword` is a forced keyword, the
// snippet would get accepted here and define a function called `unknown_keyword`.
//
// (For context, it should get rejected because the `k#` forces the intentionally unknown keyword
// `unknown_keyword` to be treated as a keyword no matter what but the token sequence (pseudo)
// Keyword(fn) Keyword(unknown_keyword) is not a valid item prefix.)
#[cfg(fail)]
forced_keywords_roundtrip::expand_to_unknown_syntax!();
//[fail]~^ ERROR expected identifier, found `k#unknown_keyword`

fn main() {}
