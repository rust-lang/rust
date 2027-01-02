//@ revisions: bpass1 bfail2 bpass3
//@ compile-flags: -Z query-dep-graph -Z public-api-hash
//@ aux-build: dep.rs
//@ ignore-backends: gcc

// Tests that private module children do not affect the public api hash
// NOTE incremental tests are not suited to test this for inline modules. Changing an inline
// module can change the parent's span, but not in incremental tests, where the file does not
// change when the code changes (since it is controlled by cfg attributes)

#![feature(rustc_attrs)]
#![crate_type = "bin"]
// FIXME bfail2 should be bpass2
// FIXME the error below should be removed when public api hash is implemented and
// `module_children` no longer includes private items
//[bfail2]~v ERROR expected dependency to be unchanged (green) but it was changed (red)
#![rustc_public_hash_unchanged(crate_name = "dep", cfg = "bfail2")]
#![rustc_public_hash_changed(crate_name = "dep", cfg = "bpass3")]

extern crate dep;

fn main() {
    dep::call_private();
}
