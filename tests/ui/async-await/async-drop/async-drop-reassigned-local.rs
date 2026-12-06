//@ edition: 2024
//@ run-pass
//@ compile-flags: -Zvalidate-mir

// Regression test for #164995: reassigning a local in an async coroutine with
// `async_drop` enabled must keep non-dropline overwrite drops synchronous and
// never corrupt `Poll::Ready` return values in `Shim(FutureDropPoll(..))`.

#![feature(async_drop, gen_blocks, async_iterator)]
#![allow(incomplete_features, unused_assignments)]

use std::async_iter::AsyncIterator;
use std::cell::RefCell;
use std::future::{AsyncDrop, Future, async_drop_in_place, ready};
use std::mem::ManuallyDrop;
use std::pin::{Pin, pin};
use std::task::{Context, Poll, Waker};

#[derive(Debug, PartialEq, Eq)]
enum Event {
    SyncDrop(usize),
    AsyncDropStart(usize),
    AsyncDropDone(usize),
    AfterAwait,
    AfterScope,
    AfterYield,
}

struct YieldN {
    remaining: usize,
}

impl Future for YieldN {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.remaining > 0 {
            self.remaining -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    }
}

struct PendingOnce<'a> {
    id: usize,
    yields: usize,
    log: &'a RefCell<Vec<Event>>,
}

impl<'a> PendingOnce<'a> {
    fn new(id: usize, log: &'a RefCell<Vec<Event>>) -> Self {
        Self { id, yields: 1, log }
    }

    fn with_yields(id: usize, yields: usize, log: &'a RefCell<Vec<Event>>) -> Self {
        Self { id, yields, log }
    }
}

impl Drop for PendingOnce<'_> {
    fn drop(&mut self) {
        self.log.borrow_mut().push(Event::SyncDrop(self.id));
    }
}

impl AsyncDrop for PendingOnce<'_> {
    async fn drop(self: Pin<&mut Self>) {
        self.log.borrow_mut().push(Event::AsyncDropStart(self.id));
        YieldN { remaining: self.yields }.await;
        self.log.borrow_mut().push(Event::AsyncDropDone(self.id));
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
}

#[allow(unused_variables)]
pub async fn exact_repro_unit() {
    async {
        let mut v = String::new();
        v = String::new();
        0
    }
    .await;
}

#[allow(unused_variables)]
async fn exact_repro_i32() -> i32 {
    async {
        let mut v = String::new();
        v = String::new();
        0
    }
    .await
}

async fn reassign_i32(cond: bool) -> i32 {
    let mut v = String::from("one");
    if cond {
        v = String::from("two");
    }
    v = String::from("three");
    ready(()).await;
    v = String::from("four");

    let mut opt = Some(String::from("opt1"));
    if cond {
        opt = None;
    } else {
        opt = Some(String::from("opt2"));
    }

    let mut pair = (String::from("a"), String::from("bb"));
    drop(pair.0);
    pair = (String::from("ccc"), String::from("dddd"));

    (v.len() + opt.map_or(0, |s| s.len()) + pair.0.len() + pair.1.len()) as i32
}

async fn reassign_tuple(cond: bool) -> (i32, i32) {
    let mut v = String::from("alpha");
    let mut opt = Some(String::from("beta"));
    if cond {
        v = String::from("gamma");
        opt = None;
    } else {
        v = String::from("delta");
        v = String::from("epsilon");
        opt = Some(String::from("zeta"));
    }
    (v.len() as i32, opt.map_or(0, |s| s.len()) as i32)
}

async fn reassign_string(cond: bool) -> String {
    let mut opt = Some(String::from("unused"));
    let mut v = String::from("start");
    if cond {
        opt = Some(String::from("branch"));
        v = String::from("chosen");
    }
    ready(()).await;
    v = String::from("final");
    opt = None;
    let _ = opt;
    v
}

async fn test_async_closures() {
    let c1 = async || {
        let mut v = String::from("hello");
        v = String::from("world!");
        ready(()).await;
        v = String::from("async_closure");
        v.len() as i32
    };
    assert_eq!(c1().await, 13);

    let captured = String::from("captured");
    let c2 = async move || {
        let mut v = captured;
        v = String::from("moved");
        let mut opt = Some(String::from("x"));
        opt = None;
        (v.len() as i32, opt.map_or(0, |s| s.len()) as i32)
    };
    assert_eq!(c2().await, (5, 0));

    let shared = String::from("shared");
    let c3 = async move || {
        let mut v = shared.clone();
        v = String::from("reassigned");
        v.len() as i32
    };
    assert_eq!(c3().await, 10);
}

fn test_async_gen() {
    let mut cx = Context::from_waker(Waker::noop());

    let mut gen_done = pin!(async gen {
        let mut v = String::from("one");
        v = String::from("two");
        yield v.len() as i32;
        ready(()).await;
        v = String::from("three");
        yield v.len() as i32;
    });
    assert_eq!(gen_done.as_mut().poll_next(&mut cx), Poll::Ready(Some(3)));
    assert_eq!(gen_done.as_mut().poll_next(&mut cx), Poll::Ready(Some(5)));
    assert_eq!(gen_done.as_mut().poll_next(&mut cx), Poll::Ready(None));

    let mut gen_mid_slot = pin!(ManuallyDrop::new(async gen {
        let mut v = String::from("initial");
        v = String::from("mid");
        yield v.len() as i32;
        v = String::from("after_yield");
        yield v.len() as i32;
    }));
    let mut gen_mid = unsafe { Pin::map_unchecked_mut(gen_mid_slot.as_mut(), |m| &mut **m) };
    assert_eq!(gen_mid.as_mut().poll_next(&mut cx), Poll::Ready(Some(3)));
    let mut drop_gen = pin!(unsafe { async_drop_in_place(gen_mid.get_unchecked_mut()) });
    assert_eq!(drop_gen.as_mut().poll(&mut cx), Poll::Ready(()));

    let log = RefCell::new(Vec::new());
    let mut gen_async_slot = pin!(ManuallyDrop::new(async gen {
        let mut v = PendingOnce::new(1, &log);
        v = PendingOnce::new(2, &log);
        let _ = v.id;
        yield 10;
        log.borrow_mut().push(Event::AfterYield);
        yield 20;
    }));
    let mut gen_async = unsafe { Pin::map_unchecked_mut(gen_async_slot.as_mut(), |m| &mut **m) };
    assert_eq!(gen_async.as_mut().poll_next(&mut cx), Poll::Ready(Some(10)));
    assert_eq!(*log.borrow(), [Event::SyncDrop(1)]);

    let mut drop_gen = pin!(unsafe { async_drop_in_place(gen_async.get_unchecked_mut()) });
    assert_eq!(drop_gen.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1), Event::AsyncDropStart(2)]);
    assert_eq!(drop_gen.as_mut().poll(&mut cx), Poll::Ready(()));
    assert_eq!(
        *log.borrow(),
        [Event::SyncDrop(1), Event::AsyncDropStart(2), Event::AsyncDropDone(2)]
    );
}

async fn test_zero_repeat() -> i32 {
    let a = async {
        let _arr = [String::new(); 0];
        0
    }
    .await;
    let b = async {
        let _arr = [String::from("unused"); 0];
        0
    }
    .await;
    a + b
}

fn test_pending_once_runtime() {
    let mut cx = Context::from_waker(Waker::noop());

    // 1. Overwriting `v = PendingOnce(2)` runs sync Drop::drop on 1 cleanly,
    // and scope-exit runs AsyncDrop::drop on 2 yielding Poll::Pending once.
    let log = RefCell::new(Vec::new());
    let mut fut = pin!(async {
        let mut v = PendingOnce::new(1, &log);
        v = PendingOnce::new(2, &log);
        let _ = v.id;
        42
    });
    assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1), Event::AsyncDropStart(2)]);
    assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready(42));
    assert_eq!(
        *log.borrow(),
        [Event::SyncDrop(1), Event::AsyncDropStart(2), Event::AsyncDropDone(2)]
    );

    // 2. Early async_drop_in_place while suspended at `.await` runs
    // AsyncDrop::drop on 2 without continuing past the yield.
    let log = RefCell::new(Vec::new());
    let mut fut_slot = pin!(ManuallyDrop::new(async {
        let mut v = PendingOnce::new(1, &log);
        v = PendingOnce::new(2, &log);
        let _ = v.id;
        YieldN { remaining: 1 }.await;
        log.borrow_mut().push(Event::AfterAwait);
        100
    }));
    let mut fut = unsafe { Pin::map_unchecked_mut(fut_slot.as_mut(), |m| &mut **m) };
    assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1)]);

    let mut drop_fut = pin!(unsafe { async_drop_in_place(fut.get_unchecked_mut()) });
    assert_eq!(drop_fut.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1), Event::AsyncDropStart(2)]);
    assert_eq!(drop_fut.as_mut().poll(&mut cx), Poll::Ready(()));
    assert_eq!(
        *log.borrow(),
        [Event::SyncDrop(1), Event::AsyncDropStart(2), Event::AsyncDropDone(2)]
    );

    // 3. Early async_drop_in_place while suspended on PendingOnce(2)'s
    // scope-exit AsyncDrop::drop completes cleanly without continuing.
    let log = RefCell::new(Vec::new());
    let mut fut_slot = pin!(ManuallyDrop::new(async {
        {
            let mut v = PendingOnce::new(1, &log);
            v = PendingOnce::new(2, &log);
            let _ = v.id;
        }
        log.borrow_mut().push(Event::AfterScope);
    }));
    let mut fut = unsafe { Pin::map_unchecked_mut(fut_slot.as_mut(), |m| &mut **m) };
    assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1), Event::AsyncDropStart(2)]);

    let mut drop_fut = pin!(unsafe { async_drop_in_place(fut.get_unchecked_mut()) });
    assert_eq!(drop_fut.as_mut().poll(&mut cx), Poll::Ready(()));
    assert_eq!(
        *log.borrow(),
        [Event::SyncDrop(1), Event::AsyncDropStart(2), Event::AsyncDropDone(2)]
    );

    // 4. Same as (3), with 2 yields so async_drop_in_place itself yields
    // Poll::Pending before completing.
    let log = RefCell::new(Vec::new());
    let mut fut_slot = pin!(ManuallyDrop::new(async {
        {
            let mut v = PendingOnce::with_yields(1, 2, &log);
            v = PendingOnce::with_yields(2, 2, &log);
            let _ = v.id;
        }
        log.borrow_mut().push(Event::AfterScope);
    }));
    let mut fut = unsafe { Pin::map_unchecked_mut(fut_slot.as_mut(), |m| &mut **m) };
    assert_eq!(fut.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1), Event::AsyncDropStart(2)]);

    let mut drop_fut = pin!(unsafe { async_drop_in_place(fut.get_unchecked_mut()) });
    assert_eq!(drop_fut.as_mut().poll(&mut cx), Poll::Pending);
    assert_eq!(*log.borrow(), [Event::SyncDrop(1), Event::AsyncDropStart(2)]);
    assert_eq!(drop_fut.as_mut().poll(&mut cx), Poll::Ready(()));
    assert_eq!(
        *log.borrow(),
        [Event::SyncDrop(1), Event::AsyncDropStart(2), Event::AsyncDropDone(2)]
    );
}

fn main() {
    block_on(exact_repro_unit());
    assert_eq!(block_on(exact_repro_i32()), 0);
    assert_eq!(block_on(reassign_i32(true)), 11);
    assert_eq!(block_on(reassign_i32(false)), 15);
    assert_eq!(block_on(reassign_tuple(true)), (5, 0));
    assert_eq!(block_on(reassign_tuple(false)), (7, 4));
    assert_eq!(block_on(reassign_string(true)), "final");
    assert_eq!(block_on(reassign_string(false)), "final");
    block_on(test_async_closures());
    test_async_gen();
    assert_eq!(block_on(test_zero_repeat()), 0);
    test_pending_once_runtime();
}
