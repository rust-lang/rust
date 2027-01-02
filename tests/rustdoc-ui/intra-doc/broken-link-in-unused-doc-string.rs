// Test that we don't ICE with broken links that don't show up in the docs.

//@ check-pass
//@ edition: 2021

/// [foo1]
//~^ WARN unresolved link to `foo1`
//~| WARN unresolved link to `foo1`
pub use {std, core};

/// [foo2]
pub use {};

/// [foo3]
//~^ WARN unresolved link to `foo3`
pub extern crate alloc;
