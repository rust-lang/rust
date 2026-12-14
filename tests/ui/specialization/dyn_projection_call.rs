//! Regression test for normalization sanity checks that
//! would have inconsistent typing envs.
//@ check-pass

#![feature(specialization)]

trait Helper {
    type Assoc;
}
impl<T> Helper for T {
    default type Assoc = u32;
}
trait Foo: Bar<<() as Helper>::Assoc> {}
trait Bar<T> {
    fn bar(&self, x: &dyn Foo) {
        x.bar(x);
    }
}

fn main() {}
