//@ run-pass
//@ check-run-results
//@ aux-build: cross_crate_decl.rs
//@ compile-flags: -O
// Tests whether calling EIIs works with the declaration in another crate.

extern crate cross_crate_decl as codegen;

#[codegen::eii1]
static EII1_IMPL: u64 = 5;

// what you would write:
fn main() {
    // directly
    println!("{}", EII1_IMPL);
    // through the alias
    println!("{}", codegen::DECL1);
}
