#![feature(associated_const_underscore)]
struct A;
impl A {
    const _: () = ();
    fn b(self) {
        self.x
        //~^ ERROR: no field `x` on type `A` [E0609]
    }
}

fn main() {}
