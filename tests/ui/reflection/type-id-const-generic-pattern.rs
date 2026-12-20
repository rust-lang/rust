#![feature(type_info)]

use std::any::TypeId;

const U8: TypeId = TypeId::of::<u8>();

fn main() {
    let x = TypeId::of::<u8>();
    let _ = match x {
        U8 => true, //~ ERROR constant of non-structural type `TypeId` in a pattern
        _ => false,
    };
}
