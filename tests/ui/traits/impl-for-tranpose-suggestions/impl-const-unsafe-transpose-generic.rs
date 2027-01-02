#![feature(const_trait_impl)]
pub const trait Add { fn add(self); }
struct Foo;
impl<T> const unsafe Add for Vec<T> { fn add(self) {} }
fn main() {}
