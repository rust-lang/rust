//@ compile-flags: -O
//@ run-pass
//! Regression test for #165309.
//!
//! A MIR optimization (GVN / JumpThreading) used to const-evaluate
//! `needs_drop::<<&u8 as Tr>::A>()` in the *pre-monomorphization* body of
//! `confuse`, where the `&'a u8: Tr` where-clause keeps `<&'a u8 as Tr>::A` a
//! rigid projection. `needs_drop` then conservatively answered `true`. Codegen
//! later re-evaluated the same constant against the monomorphized, where-clause
//! free env, where the projection normalizes to `u8` and the answer is `false`.
//! The two disagreeing answers let the optimizer fold the `match` to the wrong
//! arm, returning a `&[usize; 3]` as a `&Vec<u8>` and segfaulting -- all in
//! `#![forbid(unsafe_code)]` code.
#![forbid(unsafe_code)]

pub trait Tr {
    type A;
}
impl<'b> Tr for &'b u8 {
    type A = u8;
}

// `u8: !Drop`, so the honest answer is always `false` regardless of the
// where-clause. The optimizer must not fold this to `true`.
#[inline(never)]
fn simple<'a>() -> bool
where
    &'a u8: Tr,
{
    std::mem::needs_drop::<<&'a u8 as Tr>::A>()
}

static EMPTY: Vec<u8> = Vec::new();

#[inline(never)]
fn confuse<'a>(_: &'a u8) -> &'static Vec<u8>
where
    &'a u8: Tr,
{
    // Both arms return `&EMPTY`, so the result is `&EMPTY` no matter what
    // `needs_drop` returns. The miscompile made the optimizer believe the
    // `Ok` arm was taken while the value actually held the `Err` payload.
    let x: Result<&'static Vec<u8>, &'static [usize; 3]> = const {
        if std::mem::needs_drop::<<&'a u8 as Tr>::A>() { Ok(&EMPTY) } else { Err(&[8, 8, 8]) }
    };
    match x {
        Ok(v) => v,
        Err(_) => &EMPTY,
    }
}

fn main() {
    assert_eq!(simple(), false);

    let v: &'static Vec<u8> = confuse(&1);
    assert_eq!(v.len(), 0);
    assert_eq!(v.capacity(), 0);
    assert_eq!(*v, Vec::<u8>::new());
}
