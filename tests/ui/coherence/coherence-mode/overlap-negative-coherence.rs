//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=crate
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: negative_coherence.rs
//@[local] check-pass

// Since `&T: !DerefMut`, the two impls of `Foo` can't overlap. An upstream
// crate can rely on this with `with_negative_coherence`.
//
// FIXME: If we join the coherence domain, we recheck those impls without
// considering the negative impl.

extern crate negative_coherence;

fn main() {}

//[domain,global]~? ERROR conflicting implementations of trait `Foo`
