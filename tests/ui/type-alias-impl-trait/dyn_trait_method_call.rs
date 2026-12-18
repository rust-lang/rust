//! Regression test for #152295
//@check-pass

#![feature(type_alias_impl_trait)]

type Tait = impl Sized;

#[define_opaque(Tait)]
fn define() -> Tait {
    0u32
}
trait Foo: Bar<Tait> {}

trait Bar<T> {
    fn bar(&self, x: &dyn Foo) {
        x.bar(x);
    }
}

fn main() {}
