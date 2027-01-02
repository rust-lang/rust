//@ run-pass
//@ compile-flags: -Znext-solver=globally
//@ revisions: legacy v0
//@[v0] compile-flags: -C symbol-mangling-version=v0

#![feature(type_info)]
#![feature(ptr_metadata)]
#![feature(adt_const_params)]
#![feature(generic_const_items)]
#![feature(gca_min_const_items)]
#![feature(gca_const_items)]
#![feature(function_arg_const_generics)]
#![allow(incomplete_features, dead_code)]

use std::any::TypeId;
use std::gca;
use std::mem::type_info::TypeKind;

struct Holder<const TY: TypeId>;

const TYPE_ID_OF<T: 'static>: TypeId = TypeId::of::<T>();

const ELEMENT_TY<const TY: TypeId>: TypeId = match TY.element_ty() {
    Some(el) => el,
    None => TypeId::of::<()>(),
};

const FIELD_TY<const TY: TypeId, const I: usize>: TypeId = match TY.info() {
    TypeKind::Struct | TypeKind::Tuple if I < TY.fields(0) => TY.field(0, I).type_id(),
    _ => TypeId::of::<()>(),
};

const NEXT_FIELD<const TY: TypeId, const I: usize>: usize = match TY.info() {
    TypeKind::Struct | TypeKind::Tuple if I + 1 < TY.fields(0) => I + 1,
    _ => 0,
};

fn size_of_const_ty<const TY: TypeId>() -> usize {
    const { TY.size().unwrap() }
}

fn size_of_arg(const TY: TypeId) -> usize {
    const { TY.size().unwrap() }
}

fn array_of_type_ids<const TYS: [TypeId; 2]>() -> usize {
    const { TYS[0].size().unwrap() + TYS[1].size().unwrap() }
}

trait FastSum {
    fn fast_sum(&self) -> u32;
}

struct Leaf(u32, u32);
impl Leaf {
    fn add(a: u32, b: u32) -> u32 {
        a + b
    }
}
impl FastSum for Leaf {
    fn fast_sum(&self) -> u32 {
        self.0 + self.1
    }
}

fn call_impl_fn<const TY: TypeId>(a: u32, b: u32) -> u32 {
    let f = const {
        TY.get_impl_fn_ty("add")
            .unwrap()
            .fn_def_to_fn_ptr::<fn(u32, u32) -> u32>()
            .unwrap()
    };
    f(a, b)
}

fn call_trait<const TY: TypeId>(addr: *const ()) -> u32 {
    let ti = const { TY.trait_info_of::<dyn FastSum>().unwrap() };
    let ptr: *const dyn FastSum = std::ptr::from_raw_parts(addr, ti.get_vtable());
    unsafe { (*ptr).fast_sum() }
}

fn sum<T: 'static>(a: &T) -> u32 {
    sum_ty::<{ gca!(TYPE_ID_OF::<T>) }>(a as *const _ as *const ())
}

fn sum_fields<const TY: TypeId, const I: usize>(addr: *const ()) -> u32 {
    if const { matches!(TY.info(), TypeKind::Struct | TypeKind::Tuple) && I < TY.fields(0) } {
        let offset = const {
            match TY.info() {
                TypeKind::Struct | TypeKind::Tuple if I < TY.fields(0) => TY.field(0, I).offset(),
                _ => 0,
            }
        };
        let cur = sum_ty::<{ gca!(FIELD_TY::<TY, I>) }>(unsafe { addr.byte_add(offset) });
        if const { matches!(TY.info(), TypeKind::Struct | TypeKind::Tuple) && I + 1 < TY.fields(0) }
        {
            cur + sum_fields::<TY, { gca!(NEXT_FIELD::<TY, I>) }>(addr)
        } else {
            cur
        }
    } else {
        0
    }
}

fn sum_ty<const TY: TypeId>(addr: *const ()) -> u32 {
    match const { TY.info() } {
        TypeKind::Int => {
            if const { matches!(TY.size(), Some(1)) && !TY.is_signed() } {
                return unsafe { *(addr as *const u8) as u32 };
            }
            todo!()
        }
        TypeKind::Array => {
            let len = const { TY.array_len() };
            let elem_size = const {
                match TY.element_ty() {
                    Some(el) => match el.size() {
                        Some(s) => s,
                        None => 0,
                    },
                    None => 0,
                }
            };
            let mut total = 0;
            let mut i = 0;
            while i < len {
                total += sum_ty::<{ gca!(ELEMENT_TY::<TY>) }>(unsafe {
                    addr.byte_add(i * elem_size)
                });
                i += 1;
            }
            total
        }
        TypeKind::Struct | TypeKind::Tuple => sum_fields::<TY, 0>(addr),
        _ => todo!(),
    }
}

#[allow(dead_code)]
struct Inner {
    x: u8,
    arr: [u8; 3],
}

#[allow(dead_code)]
struct Outer {
    a: Inner,
    b: (u8, [u8; 2]),
    c: u8,
}

const U16_TY: TypeId = TypeId::of::<u16>();

fn main() {
    let _h: Holder<{ TypeId::of::<u64>() }> = Holder::<{ TypeId::of::<u64>() }>;
    assert_eq!(size_of_const_ty::<{ TypeId::of::<u32>() }>(), 4);
    assert_eq!(size_of_const_ty::<{ gca!(TYPE_ID_OF::<[u8; 10]>) }>(), 10);
    assert_eq!(size_of_arg(U16_TY), 2);
    assert_eq!(array_of_type_ids::<{ [TypeId::of::<u8>(), TypeId::of::<u64>()] }>(), 9);

    assert_eq!(call_impl_fn::<{ TypeId::of::<[Leaf; 2]>().element_ty().unwrap() }>(10, 32), 42);
    let leaf = Leaf(11, 22);
    assert_eq!(call_trait::<{ TypeId::of::<Leaf>() }>(&leaf as *const _ as *const ()), 33);

    assert_eq!(sum(&[[1u8, 2u8], [7u8, 9u8]]), 19);
    assert_eq!(sum(&[[[[[[1u8, 2u8]; 2]; 2]; 2]; 2]; 2]), 96);
    assert_eq!(
        sum(&Outer { a: Inner { x: 1, arr: [2, 3, 4] }, b: (5, [6, 7]), c: 8 }),
        36
    );
}
