#![feature(arbitrary_self_types)]

mod m {
    pub struct Foo;
    pub struct W(pub Foo);
    impl W {
        fn private(&self) {}
    }
}

impl std::ops::Deref for m::W {
    type Target = m::Foo;
    fn deref(&self) -> &m::Foo {
        &self.0
    }
}

fn main() {
    Box::new(m::W(m::Foo)).private(); //~ ERROR method `private` is private
}
