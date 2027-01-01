//! Regression test for <https://github.com/rust-lang/rust/issues/124298>.
//! Do not treat `Option<Foo> x` as a const argument that needs braces.

struct Foo;
struct Bar;

impl From<Option<Foo> x> for Bar {}
//~^ ERROR expected one of `!`, `+`, `,`, `::`, or `>`, found `x`

fn main() {}
