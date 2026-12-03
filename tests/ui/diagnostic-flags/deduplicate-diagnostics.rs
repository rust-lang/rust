//! Test that `-Z deduplicate-diagnostics` flag properly deduplicates diagnostic messages.

//@ revisions: duplicate deduplicate
//@[deduplicate] compile-flags: -Z deduplicate-diagnostics=yes

#[derive(Unresolved)] //~ ERROR cannot find derive macro `Unresolved` in this scope
                      //[duplicate]~| ERROR cannot find derive macro `Unresolved` in this scope
struct S;

#[global_allocator]
static A: usize = 0;
//~^ ERROR E0277
//[duplicate]~| ERROR E0277
//[duplicate]~| ERROR E0277
//[duplicate]~| ERROR E0277

fn main() {}
