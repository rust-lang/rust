//@ revisions: complete
//@ compile-flags: -Zcoherence-mode=crate
//@ aux-build: blanket_key.rs
//@ check-pass

// In `complete`, both dependencies share a domain. `blanket_key` saw the whole
// domain and already checked its impl against the blanket impl. Rechecking
// them here would reject the pair because an upstream crate could add
// `impl Bound for Key`.

extern crate blanket_impls;
extern crate blanket_key;

fn main() {}
