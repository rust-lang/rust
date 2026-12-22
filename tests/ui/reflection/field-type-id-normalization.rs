//@ run-pass

#![feature(type_info, const_trait_impl, const_cmp)]
#![allow(incomplete_features, dead_code)]

use std::any::TypeId;

const N: usize = 2;

struct Primitive(pub u8);
struct Literal(pub [u8; 2]);
struct Named(pub [u8; N]);
struct Expression(pub [u8; 1 + 1]);
struct Generic<const N: usize>(pub [u8; N]);

trait Trait {
    type Assoc;
}

impl Trait for () {
    type Assoc = u8;
}

struct Associated(pub <() as Trait>::Assoc);

macro_rules! check {
    ($container:ty, $field:ty) => {{
        const REFLECTED: TypeId =
            TypeId::of::<$container>().field(0, 0).type_id();
        const DIRECT: TypeId = TypeId::of::<$field>();

        const { assert!(REFLECTED == DIRECT) };
        assert_eq!(REFLECTED, DIRECT);
    }};
}

fn main() {
    check!(Primitive, u8);
    check!(Literal, [u8; 2]);
    check!(Named, [u8; 2]);
    check!(Expression, [u8; 2]);
    check!(Generic<2>, [u8; 2]);
    check!(Associated, u8);
    check!(([u8; N],), [u8; 2]);
}
