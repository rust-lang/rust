//! Regression test for #152295

#![feature(type_alias_impl_trait)]
type Tait = impl Sized;
//~^ ERROR: unconstrained opaque type
trait Foo: Bar<Tait> {}
trait Bar<T> {
    fn bar(&self, x: &dyn Foo) {
        x.bar(x);
    }
}
fn main() {}
