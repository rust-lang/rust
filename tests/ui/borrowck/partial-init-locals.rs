//@ aux-build:partial_init_non_exhaustive.rs

#![allow(incomplete_features)]
#![feature(const_precise_live_drops, partial_init_locals, unsafe_fields)]
#![warn(unused_mut)]

extern crate partial_init_non_exhaustive;

struct Single(u8);
struct Nested(Single);
struct DropWrap(Nested);

impl Drop for DropWrap {
    fn drop(&mut self) {}
}

struct DropLeaf;

impl Drop for DropLeaf {
    fn drop(&mut self) {}
}

mod inner {
    pub struct HasPriv {
        pub vis: i32,
        priv_field: i32,
    }

    pub struct OuterPriv {
        pub inner: HasPriv,
        hidden: i32,
    }

    pub fn make_inner() -> HasPriv {
        HasPriv { vis: 1, priv_field: 2 }
    }

    pub fn make_outer() -> OuterPriv {
        OuterPriv { inner: make_inner(), hidden: 3 }
    }

    pub struct HasPrivUnion(pub super::MyUnion, i32);

    pub fn make_priv_union() -> HasPrivUnion {
        HasPrivUnion(super::MyUnion { a: 0 }, 4)
    }
}

pub union MyUnion {
    pub a: u8,
    pub b: u16,
}

struct WithUnsafe {
    pub safe_val: i32,
    pub unsafe secret: i32,
}

trait Assoc {
    type Pair;
}

impl<'a> Assoc for &'a i32 {
    type Pair = (&'a i32, i32);
}

struct Holder<'a> {
    inner: <&'a i32 as Assoc>::Pair,
    tag: i32,
}

fn make_byte() -> u8 {
    2
}

fn private_field() {
    let mut s: inner::HasPriv;
    s.vis = 10; //~ ERROR E0381
}

fn non_exhaustive() {
    let mut pair: partial_init_non_exhaustive::Pair;
    pair.a = String::from("left"); //~ ERROR E0381
}

fn missing_mut() {
    let single: Single;
    single.0 = 1; //~ ERROR E0594
}

fn assign_twice() {
    let pair: (i32, i32);
    pair.0 = 1; //~ ERROR E0594
    pair.1 = 2; //~ ERROR E0594
    pair = (3, 4); //~ ERROR E0384
}

fn uninit_box() {
    let boxed: Box<i32>;
    *boxed = 1; //~ ERROR E0381
    boxed = Box::new(2);
}

fn drop_struct() {
    let mut drop_mut: DropWrap;
    drop_mut.0.0.0 = 1; //~ ERROR E0381

    let drop_imm: DropWrap;
    drop_imm.0.0.0 = 1; //~ ERROR E0381
    //~^ ERROR E0594
}

fn union_still_rejected() {
    unsafe {
        let mut u: MyUnion;
        u.a = 1; //~ ERROR E0381

        let mut pair: (MyUnion, i32);
        pair.0.a = 1; //~ ERROR E0381

        let mut ok: (MyUnion, i32);
        ok.0 = MyUnion { a: 0 };
        ok.0.a = 1;
    }
}

fn unsafe_field() {
    let mut item: WithUnsafe;
    item.safe_val = 1;
    unsafe {
        item.secret = 2;
    }
    let _ = item.safe_val;

    let mut bad: WithUnsafe;
    bad.secret = 2; //~ ERROR E0133
}

const fn const_drop() {
    let mut pair: (DropLeaf, u32); //~ ERROR E0493
    pair.0 = DropLeaf;
}

fn mut_borrow<'a>(r: &'a i32) -> &'a mut i32 {
    let mut x: (&'a i32, i32);
    x.0 = r;
    &mut *x.0 //~ ERROR E0596
}

fn mut_borrow_assoc_type<'a>(r: &'a i32, cond: bool) -> &'a mut i32 {
    let mut s: Holder<'a>;
    if cond {
        s.tag = 0;
        loop {}
    }
    s.inner.0 = r;
    s.inner.1 = 0;
    &mut *s.inner.0 //~ ERROR E0596
}

struct DropGuard<'a>(&'a mut String);

impl Drop for DropGuard<'_> {
    fn drop(&mut self) {}
}

fn drop_keeps_borrow() {
    let mut text = String::new();
    let mut pair: (DropGuard<'_>, i32);
    pair.0 = DropGuard(&mut text);
    drop(text); //~ ERROR E0505
}

fn uninit_private_subplace_rejected(cond: bool) {
    let mut pair: (inner::HasPriv, i32);
    pair.0.vis = 5; //~ ERROR E0381

    let mut cond_pair: (inner::HasPriv, i32);
    if cond {
        cond_pair.0 = inner::make_inner();
    }
    cond_pair.0.vis = 5; //~ ERROR E0381

    let imm_pair: (inner::HasPriv, i32);
    imm_pair.0 = inner::make_inner(); //~ ERROR E0594
    imm_pair.0.vis = 5; //~ ERROR E0594

    let mut moved_outer: (inner::OuterPriv, i32);
    moved_outer.0 = inner::make_outer();
    let _moved = moved_outer.0.inner;
    moved_outer.0.inner.vis = 5; //~ ERROR E0382

    let mut non_exhaustive_pair: (partial_init_non_exhaustive::Pair, i32);
    non_exhaustive_pair.0.a = String::from("left"); //~ ERROR E0381

    let mut moved_priv_pair: (inner::HasPriv, i32);
    moved_priv_pair.0 = inner::make_inner();
    let _moved_priv = moved_priv_pair.0;
    moved_priv_pair.0.vis = 5; //~ ERROR E0382

    let mut priv_union: inner::HasPrivUnion;
    if cond {
        priv_union = inner::make_priv_union();
        let _moved = priv_union.0;
    }
    priv_union.0.a = 1; //~ ERROR E0381
}

fn moved_box() {
    let mut boxed = Box::new(inner::make_inner());
    let _moved = *boxed;
    (*boxed).vis = 5; //~ ERROR E0382
}

fn two_moves_keeps_outer_name() {
    let mut outer = inner::make_outer();
    let _first = outer.inner;
    outer.inner = inner::make_inner();
    let _second = outer;
    outer.inner.vis = 1; //~ ERROR E0382
}

fn main() {
    let mut single: Single;
    single.0 = 1;
    let _ = &single.0;
    let _ = &single;

    let mut nested: Nested;
    nested.0.0 = make_byte();
    let _ = &nested;

    let mut pair: (i32, i32);
    pair.0 = 123;
    let weird = pair.1; //~ ERROR E0381
    println!("{}", weird);
}
