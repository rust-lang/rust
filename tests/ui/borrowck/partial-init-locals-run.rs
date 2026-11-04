//@ run-pass
//@ revisions: noopt opt
//@[noopt] compile-flags: -C opt-level=0
//@[opt] compile-flags: -C opt-level=3

#![allow(incomplete_features)]
#![feature(partial_init_locals, coroutines, coroutine_trait, stmt_expr_attributes, unsafe_fields)]
#![allow(dead_code)]

use std::ops::{Coroutine, CoroutineState};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Droppy;

impl Drop for Droppy {
    fn drop(&mut self) {
        COUNTER.fetch_add(1, Ordering::Relaxed);
    }
}

struct WithCopySibling {
    text: String,
    droppy: Droppy,
    num: u32,
}

struct TwoDrops {
    first: Droppy,
    second: Droppy,
}

struct NestedDrops {
    inner: TwoDrops,
    extra: Droppy,
}

struct WithUnsafe {
    safe_val: i32,
    unsafe secret: i32,
}

mod inner {
    pub struct HasPriv {
        pub vis: i32,
        hidden: i32,
    }

    impl HasPriv {
        pub fn new(vis: i32, hidden: i32) -> Self {
            Self { vis, hidden }
        }

        pub fn total(&self) -> i32 {
            self.vis + self.hidden
        }
    }
}

fn reset_counter() {
    COUNTER.store(0, Ordering::Relaxed);
}

#[track_caller]
fn assert_drops(expected: usize) {
    assert_eq!(COUNTER.load(Ordering::Relaxed), expected);
}

fn conditional(cond: bool) {
    reset_counter();
    {
        struct A(Droppy);
        let mut a: A;
        if cond {
            a.0 = Droppy;
        }
    }
    assert_drops(if cond { 1 } else { 0 });
}

fn copy_field(init_num: bool, early: bool) -> u32 {
    let mut item: WithCopySibling;
    item.text = String::from("owned");
    item.droppy = Droppy;
    if early {
        return 7;
    }
    if init_num {
        item.num = 42;
        assert_eq!(item.num, 42);
    }
    assert_eq!(item.text, "owned");
    0
}

fn partial_drop() {
    let mut pair: TwoDrops;
    pair.first = Droppy;

    let mut nested: NestedDrops;
    nested.inner.first = Droppy;
}

fn overwrite_field() {
    let mut pair: TwoDrops;
    pair.first = Droppy;
    pair.first = Droppy;
    assert_drops(1);
    pair.second = Droppy;
}

fn make_droppy() -> Droppy {
    Droppy
}

fn call_return_completes_init() {
    let mut pair: (Droppy, u32);
    pair.0 = make_droppy();
    pair.1 = 9;
    let moved = pair;
    assert_eq!(moved.1, 9);
}

fn unsafe_field() {
    let mut item: WithUnsafe;
    item.safe_val = 10;
    unsafe {
        item.secret = 20;
        assert_eq!(item.safe_val, 10);
        assert_eq!(item.secret, 20);
    }
}

fn moved_tuple() {
    let mut pair = (1, String::from("owned"));
    match pair {
        moved => {
            pair.0 = 2;
            assert_eq!(moved.0, 1);
            assert_eq!(pair.0, 2);
        }
    }
}

fn make_coroutine() -> impl Coroutine<Yield = (), Return = (Droppy, i32)> + Unpin {
    #[coroutine] || {
        let mut t: (Droppy, i32);
        t.0 = Droppy;
        yield;
        t.1 = 88;
        t
    }
}

fn across_yield() {
    reset_counter();
    {
        let mut coro = make_coroutine();
        assert!(matches!(Pin::new(&mut coro).resume(()), CoroutineState::Yielded(())));
        let CoroutineState::Complete(t) = Pin::new(&mut coro).resume(()) else {
            panic!("coroutine did not complete");
        };
        assert_eq!(t.1, 88);
    }
    assert_drops(1);

    reset_counter();
    {
        let mut coro = make_coroutine();
        assert!(matches!(Pin::new(&mut coro).resume(()), CoroutineState::Yielded(())));
    }
    assert_drops(1);
}

fn private_field() {
    let mut pair: (inner::HasPriv, i32);
    pair.0 = inner::HasPriv::new(1, 2);
    pair.0.vis = 10;
    pair.1 = 30;
    assert_eq!(pair.0.total() + pair.1, 42);
}

fn moved_box() {
    let mut boxed: Box<(String, String)> = Box::new((String::from("a"), String::from("b")));
    let moved = *boxed;
    (*boxed).0 = String::from("c");
    (*boxed).1 = String::from("d");
    let again = *boxed;
    assert_eq!(moved.0, "a");
    assert_eq!(again.1, "d");

    reset_counter();
    let moved_drops = {
        let mut half = Box::new((Droppy, Droppy));
        let moved_drops = *half;
        (*half).0 = Droppy;
        moved_drops
    };
    assert_drops(1);
    drop(moved_drops);
    assert_drops(3);
}

union Slot {
    a: u8,
    b: u16,
}

fn moved_union() {
    let mut pair: (Slot, i32);
    pair.0 = Slot { a: 3 };
    let moved = pair.0;
    pair.0.a = 7;
    pair.1 = 2;
    assert_eq!(unsafe { moved.a }, 3);
    assert_eq!(unsafe { pair.0.a } as i32 + pair.1, 9);

    let mut nested: ((Slot, i32), i32);
    nested.0 = (Slot { a: 1 }, 2);
    let moved_inner = nested.0;
    nested.0.0.a = 6;
    nested.0.1 = 7;
    nested.1 = 9;
    assert_eq!(unsafe { moved_inner.0.a }, 1);
    assert_eq!(unsafe { nested.0.0.a } as i32 + nested.0.1 + nested.1, 22);
}

fn main() {
    conditional(std::hint::black_box(false));
    conditional(std::hint::black_box(true));

    reset_counter();
    assert_eq!(copy_field(false, true), 7);
    assert_drops(1);

    reset_counter();
    assert_eq!(copy_field(true, false), 0);
    assert_drops(1);

    reset_counter();
    assert_eq!(copy_field(false, false), 0);
    assert_drops(1);

    reset_counter();
    partial_drop();
    assert_drops(2);

    reset_counter();
    overwrite_field();
    assert_drops(3);

    reset_counter();
    call_return_completes_init();
    assert_drops(1);

    unsafe_field();
    moved_tuple();
    across_yield();
    private_field();
    moved_box();
    moved_union();
}
