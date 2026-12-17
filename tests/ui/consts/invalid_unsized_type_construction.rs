//! Regression test for #154779

struct Data([[&'static str]; 1]);
//~^ ERROR: the size for values of type `[&'static str]` cannot be known at compilation time
const _: &'static Data = unsafe { &*(&[] as *const Data) };
//~^ ERROR: the type `[[&str]; 1]` has an unknown layout
fn main() {}
