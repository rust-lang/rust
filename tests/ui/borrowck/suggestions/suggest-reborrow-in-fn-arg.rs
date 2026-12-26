//@ run-rustfix
// Issue #81772.
#![allow(unused)]
struct Foo<'a>(&'a mut ()) where Self: 'a;

impl<'a> Foo<'a> where Self: 'a {
    fn eat(self) {
        std::mem::forget(self);
    }

    fn new(thing: &'a mut ()) -> Self {
        Foo(thing)
    }
}

impl<'a> Drop for Foo<'a> where Self: 'a { fn drop(&mut self) {} }

impl<'a> From<&'a mut ()> for Foo<'a> where Self: 'a {
    fn from(thing: &'a mut ()) -> Self {
        Foo(thing)
    }
}

fn main() {
    let mut x = ();
    let y = &mut x;
    // these work:
    //let mut z = Foo::new(y);
    //let mut z = Foo::from(&mut *y);
    // this one fails:
    let mut z = Foo::from(y);
    let diverges = false;
    if diverges {
        return;
    }
    &mut z.0;
    z.eat();
    &mut *y; //~ ERROR: borrow of moved value
}
