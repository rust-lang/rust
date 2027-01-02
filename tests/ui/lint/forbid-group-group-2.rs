// Check what happens when we forbid a bigger group but
// then deny a subset of that group.

#![forbid(warnings)]

#[allow(nonstandard_style)]
//~^ ERROR incompatible with previous
//~| ERROR incompatible with previous
//~| ERROR incompatible with previous
fn main() {}
