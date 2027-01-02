#![feature(const_trait_impl)]
pub const trait Add { fn add(self); }
struct Foo;
impl const unsafe Add for Foo { fn add(self) {} }
fn main() {}
