#![feature(type_info)]

use std::any::TypeId;

pub struct Foo;
impl Foo {
    fn meow() -> i32 {
        2
    }

    pub fn bwa() -> i32 {
        3
    }

    const Bar: () = ();

    pub const Aaa: () = ();
}

pub const A: bool = {
    let type_id = TypeId::of::<Foo>();

    type_id.get_impl_fn_ty("meow").is_some()
        && type_id.get_impl_fn_ty("bwa").is_some()
        && type_id.get_impl_const("Bar").is_some()
        && type_id.get_impl_const("Aaa").is_some()
};

const _: () = assert!(A == true);
