//@ build-pass
//@ compile-flags: -Znext-solver=globally

#![feature(type_info)]

use std::any::TypeId;
use std::mem::type_info::TypeMaterializer;

#[allow(unused)]
pub struct Hello {
    field: u8
}

const FIELD_TYPE_ID: TypeId = const {
    TypeId::of::<Hello>().field(0, 0).type_id()
};

type FieldType = <() as TypeMaterializer<FIELD_TYPE_ID>>::Ty;

fn main() {
    assert_eq!(FieldType::default(), 0u8);
}
