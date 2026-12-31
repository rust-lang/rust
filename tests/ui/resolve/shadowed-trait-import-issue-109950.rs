// Don't suggest reimporting a local trait shadowed by a type parameter.
use crate::a::B;

mod a {
    pub trait B {}
}

struct C<B: B>(B); //~ ERROR expected trait, found type parameter `B`

fn main() {}
