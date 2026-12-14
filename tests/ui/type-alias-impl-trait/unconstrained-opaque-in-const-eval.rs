//! regression test for #148888
#![feature(type_alias_impl_trait)]

type Foo = impl Send;
//~^ ERROR: unconstrained opaque type

trait Trait {
    const CONST: u32;
}

impl Trait for Foo {
    const CONST: u32 = 0;
}

#[repr(u32)]
enum QSelfInConst {
    Variant = <Foo as Trait>::CONST,
}

fn main() {}
