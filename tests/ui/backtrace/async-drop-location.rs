//@ revisions: original cleaned
//@ edition: 2024
//@ only-linux
//@ needs-unwind
//@ compile-flags: -g -Cstrip=none -Copt-level=0
//@[original] compile-flags: -Zmir-opt-level=0
//@[original] run-pass
//@[cleaned] compile-flags: -Zmir-opt-level=1
//@[cleaned] run-fail
//@[cleaned] error-pattern: core/src/ptr/mod.rs:

use std::backtrace::Backtrace;
use std::future::pending;
use std::task::{Context, Waker};

struct Guard;

impl Drop for Guard {
    #[inline(never)]
    fn drop(&mut self) {
        let trace = Backtrace::force_capture().to_string();
        let mut lines = trace.lines();
        lines.find(|line| line.contains("drop_glue::<async_drop_location::worker::")).unwrap();
        let location = lines.next().unwrap();
        assert!(location.contains("async-drop-location.rs:"), "{location}");
    }
}

async fn worker() {
    let _transient = std::hint::black_box(91_u32);
    let _guard = Guard;
    pending::<()>().await;
}

fn main() {
    let mut future = Box::pin(worker());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(future.as_mut().poll(&mut cx).is_pending());
    drop(future);
}
