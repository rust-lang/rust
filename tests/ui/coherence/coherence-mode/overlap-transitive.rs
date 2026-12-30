//@ compile-flags: -Zcoherence-mode=domain=other
//@ aux-build: plain_client.rs

// We can have two impls in an upstream crate that can only conflict if we write
// an impl in a (local) crate in the same coherence domain. We want to error on
// that.

extern crate other_domain;
extern crate plain_client;

impl other_domain::OtherDomainTrait for plain_client::Key {}

fn main() {}

//~? ERROR was compiled with only part of coherence domain
