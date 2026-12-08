//@ run-pass
//@ compile-flags: -C symbol-mangling-version=v0

// Regression test for https://github.com/rust-lang/rust/issues/167248
// Ensure that reflecting on a field whose type contains an unevaluated constant
// does not produce a duplicate `drop_glue` mono item with the same v0 symbol.

#![feature(type_info)]

use std::any::TypeId;
use std::mem::type_info::TypeKind;

const PAGE_BITS: usize = 10;
const PAGE_SIZE: usize = 1 << PAGE_BITS;

trait Reflect {
    fn reflect(&self);
}

impl<T> Reflect for T {
    fn reflect(&self) {}
}

struct Page<V> {
    slots: Box<[Option<V>; PAGE_SIZE]>,
}

const fn field_reflect_vtable<T: 'static>() -> Option<&'static ()> {
    let TypeKind::Struct(s) = const { TypeId::of::<T>().type_info().kind } else {
        panic!("expected struct");
    };
    let field_ty = s.fields[0].ty;
    let info = field_ty.trait_info_of::<dyn Reflect>()?;
    Some(unsafe { &*(info.vtable_ptr().as_ptr() as *const ()) })
}

fn main() {
    let _vtable = const { field_reflect_vtable::<Page<String>>() };
    let _page: Page<String> = Page { slots: Box::new([const { None }; PAGE_SIZE]) };
}
