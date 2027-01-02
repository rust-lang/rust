//@ run-pass
//@ aux-build: may_spec_export.rs
//@ compile-flags: -Znext-solver=globally

extern crate may_spec_export;

fn main() {
    // Instantiating `split_first` here needs the upstream symbol for `first`. If the upstream
    // collector treats its ambiguous marker as impossible, this fails with missing optimized MIR.
    assert_eq!(may_spec_export::split_first(&[42, 0]).0, 42);
}
