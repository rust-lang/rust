//@ run-pass
//@ revisions: current next
//@[next] compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver (explicit revisions)

#![feature(type_info)]

use std::any::TypeId;

struct Holder<const TY: TypeId>;

trait Tag {
    const ID: u32;
}

// Distinct trait impls for higher-ranked vs `'static` fn pointers.
impl Tag for Holder<{ TypeId::of::<fn(&u8)>() }> {
    const ID: u32 = 1;
}

impl Tag for Holder<{ TypeId::of::<fn(&'static u8)>() }> {
    const ID: u32 = 2;
}

// Distinct trait impls for different bound-variable arities / sharing.
impl Tag for Holder<{ TypeId::of::<for<'a, 'b> fn(&'a u8, &'b u8)>() }> {
    const ID: u32 = 3;
}

impl Tag for Holder<{ TypeId::of::<for<'a> fn(&'a u8, &'a u8)>() }> {
    const ID: u32 = 4;
}

// Distinct trait impls for nested De Bruijn binders with swapped argument order.
impl Tag for Holder<{ TypeId::of::<for<'a> fn(for<'b> fn(&'a u8, &'b u8))>() }> {
    const ID: u32 = 5;
}

impl Tag for Holder<{ TypeId::of::<for<'a> fn(for<'b> fn(&'b u8, &'a u8))>() }> {
    const ID: u32 = 6;
}

// Nested binder combined with `'static` (erased region inside nested HRTB).
impl Tag for Holder<{ TypeId::of::<for<'a> fn(&'a u8, for<'b> fn(&'static u8, &'b u8))>() }> {
    const ID: u32 = 7;
}

fn id<T>(x: T) -> T {
    x
}

fn take_hrtb(_: Holder<{ TypeId::of::<for<'a> fn(&'a u8)>() }>) {}

fn take_nested(_: Holder<{ TypeId::of::<for<'a> fn(for<'b> fn(&'a u8, &'b u8))>() }>) {}

fn with_outer_binder(f: for<'r> fn(&'r u8, Holder<{ TypeId::of::<for<'a> fn(&'a u8)>() }>)) {
    let x = 0u8;
    f(&x, Holder::<{ TypeId::of::<for<'b> fn(&'b u8)>() }>);
}

fn main() {
    // Alpha-equivalence of bound lifetime names (`for<'a>` == `for<'b>` == elided `fn(&u8)`).
    let a: Holder<{ TypeId::of::<for<'a> fn(&'a u8)>() }> =
        Holder::<{ TypeId::of::<for<'b> fn(&'b u8)>() }>;
    let b: Holder<{ TypeId::of::<fn(&u8)>() }> = id(a);
    take_hrtb(b);

    // Passing `'static` fn pointer `TypeId` through generic inference (`Generalizer`) and NLL.
    let s: Holder<{ TypeId::of::<fn(&'static u8)>() }> =
        id(Holder::<{ TypeId::of::<fn(&'static u8)>() }>);
    let _ = s;

    // Alpha-equivalence of multi-lifetime binders (including reordered binder declarations).
    let pair: Holder<{ TypeId::of::<for<'a, 'b> fn(&'a u8, &'b u8)>() }> =
        Holder::<{ TypeId::of::<for<'x, 'y> fn(&'x u8, &'y u8)>() }>;
    let pair_reordered: Holder<{ TypeId::of::<for<'a, 'b> fn(&'b u8, &'a u8)>() }> = id(pair);
    let _ = pair_reordered;

    // Alpha-equivalence of nested De Bruijn binders.
    let nested: Holder<{ TypeId::of::<for<'a> fn(for<'b> fn(&'a u8, &'b u8))>() }> =
        Holder::<{ TypeId::of::<for<'x> fn(for<'y> fn(&'x u8, &'y u8))>() }>;
    take_nested(id(nested));

    let nested_swapped: Holder<{ TypeId::of::<for<'a> fn(for<'b> fn(&'b u8, &'a u8))>() }> =
        Holder::<{ TypeId::of::<for<'x> fn(for<'y> fn(&'y u8, &'x u8))>() }>;
    let _ = id(nested_swapped);

    let nested_static: Holder<
        { TypeId::of::<for<'a> fn(&'a u8, for<'b> fn(&'static u8, &'b u8))>() },
    > = Holder::<{ TypeId::of::<for<'x> fn(&'x u8, for<'y> fn(&'static u8, &'y u8))>() }>;
    let _ = id(nested_static);

    with_outer_binder(|_, _| {});

    // Verify each distinct `TypeId` resolves to its own `Tag` impl.
    assert_eq!(<Holder<{ TypeId::of::<for<'b> fn(&'b u8)>() }> as Tag>::ID, 1);
    assert_eq!(<Holder<{ TypeId::of::<fn(&'static u8)>() }> as Tag>::ID, 2);
    assert_eq!(<Holder<{ TypeId::of::<for<'x, 'y> fn(&'x u8, &'y u8)>() }> as Tag>::ID, 3);
    assert_eq!(<Holder<{ TypeId::of::<for<'z> fn(&'z u8, &'z u8)>() }> as Tag>::ID, 4);
    assert_eq!(
        <Holder<{ TypeId::of::<for<'x> fn(for<'y> fn(&'x u8, &'y u8))>() }> as Tag>::ID,
        5
    );
    assert_eq!(
        <Holder<{ TypeId::of::<for<'x> fn(for<'y> fn(&'y u8, &'x u8))>() }> as Tag>::ID,
        6
    );
    assert_eq!(
        <Holder<
            { TypeId::of::<for<'x> fn(&'x u8, for<'y> fn(&'static u8, &'y u8))>() },
        > as Tag>::ID,
        7
    );
}
