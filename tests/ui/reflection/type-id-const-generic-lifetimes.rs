//@ run-pass
//@ compile-flags: -Znext-solver=globally

#![feature(type_info)]
#![feature(generic_const_items)]
#![feature(gca_min_const_items)]
#![feature(gca_const_items)]
#![allow(incomplete_features)]

use std::any::TypeId;
use std::fmt::Debug;
use std::gca;
use std::mem::size_of;
use std::mem::type_info::{self, TypeKind};

struct Ref<'a>(&'a u8);

struct S {
    label: &'static str,
}

struct Holder<const TY: TypeId>;

const TYPE_INFO_OF<T: ?Sized>: TypeId = type_info::of::<T>();

fn ty_size<const TY: TypeId>() -> Option<usize> {
    const { TY.size() }
}

fn ty_points_to<const TY: TypeId>() -> Option<TypeId> {
    const { TY.points_to() }
}

fn ty_kind<const TY: TypeId>() -> TypeKind {
    const { TY.info() }
}

fn inspect_borrowed<'a>(val: &'a u8) -> (Option<usize>, Option<TypeId>, TypeKind) {
    assert_eq!(*val, 7);
    (
        ty_size::<{ gca!(TYPE_INFO_OF::<&'a u8>) }>(),
        ty_points_to::<{ gca!(TYPE_INFO_OF::<&'a u8>) }>(),
        ty_kind::<{ gca!(TYPE_INFO_OF::<&'a u8>) }>(),
    )
}

fn with_holder_ref<'a>(
    h: &'a Holder<{ TypeId::of::<&'static str>() }>,
) -> &'a Holder<{ TypeId::of::<&'static str>() }> {
    h
}

fn main() {
    // &'static str
    assert_eq!(ty_size::<{ TypeId::of::<&'static str>() }>(), Some(size_of::<&'static str>()));
    assert_eq!(ty_points_to::<{ TypeId::of::<&'static str>() }>(), Some(TypeId::of::<str>()));
    assert!(matches!(ty_kind::<{ TypeId::of::<&'static str>() }>(), TypeKind::Reference));

    // &'static u8
    assert_eq!(ty_size::<{ TypeId::of::<&'static u8>() }>(), Some(size_of::<&'static u8>()));
    assert_eq!(ty_points_to::<{ TypeId::of::<&'static u8>() }>(), Some(TypeId::of::<u8>()));
    assert!(matches!(ty_kind::<{ TypeId::of::<&'static u8>() }>(), TypeKind::Reference));

    // dyn Debug
    assert_eq!(ty_size::<{ TypeId::of::<dyn Debug>() }>(), None);
    assert_eq!(ty_points_to::<{ TypeId::of::<dyn Debug>() }>(), None);
    assert!(matches!(ty_kind::<{ TypeId::of::<dyn Debug>() }>(), TypeKind::DynTrait));

    // dyn Fn(&u8)
    assert_eq!(ty_size::<{ TypeId::of::<dyn Fn(&u8)>() }>(), None);
    assert_eq!(ty_points_to::<{ TypeId::of::<dyn Fn(&u8)>() }>(), None);
    assert!(matches!(ty_kind::<{ TypeId::of::<dyn Fn(&u8)>() }>(), TypeKind::DynTrait));

    // Ref<'static>
    let r = Ref(&1);
    assert_eq!(*r.0, 1);
    assert_eq!(ty_size::<{ TypeId::of::<Ref<'static>>() }>(), Some(size_of::<Ref<'static>>()));
    assert_eq!(ty_points_to::<{ TypeId::of::<Ref<'static>>() }>(), None);
    assert!(matches!(ty_kind::<{ TypeId::of::<Ref<'static>>() }>(), TypeKind::Struct));

    // fn(&'static u8)
    assert_eq!(
        ty_size::<{ TypeId::of::<fn(&'static u8)>() }>(),
        Some(size_of::<fn(&'static u8)>()),
    );
    assert_eq!(ty_points_to::<{ TypeId::of::<fn(&'static u8)>() }>(), None);
    assert!(matches!(ty_kind::<{ TypeId::of::<fn(&'static u8)>() }>(), TypeKind::FnPtr));

    // TypeId::of::<S>().field(0, 0).type_id() where field is &'static str
    let s = S { label: "hi" };
    assert_eq!(s.label, "hi");
    assert_eq!(
        ty_size::<{ TypeId::of::<S>().field(0, 0).type_id() }>(),
        Some(size_of::<&'static str>()),
    );
    assert_eq!(
        ty_points_to::<{ TypeId::of::<S>().field(0, 0).type_id() }>(),
        Some(TypeId::of::<str>()),
    );
    assert!(matches!(
        ty_kind::<{ TypeId::of::<S>().field(0, 0).type_id() }>(),
        TypeKind::Reference,
    ));

    // type_info::of::<&'a u8>() via gca!
    let local = 7u8;
    let (size, points_to, kind) = inspect_borrowed(&local);
    assert_eq!(size, Some(size_of::<&u8>()));
    assert_eq!(points_to, Some(TypeId::of::<u8>()));
    assert!(matches!(kind, TypeKind::Reference));

    // Holder with a TypeId containing a lifetime behind an outer live reference
    let h = Holder::<{ TypeId::of::<&'static str>() }>;
    let _h_ref = with_holder_ref(&h);
}
