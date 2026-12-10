// Compiler:
//   exec-arg: -Zinline-mir=no
//
// Run-time:
//   status: 0
//   stdout: inlined: caught, 4 drops
//     outlined: caught, 4 drops

// Each level unwinds only through its cleanup's resume: if GCC does not see that resume throw,
// the callers' destructors are skipped and the panic escapes `catch_unwind`.

use std::hint::black_box;
use std::panic;
use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline(never)]
fn thrower(value: u32) {
    if black_box(value) != 0 {
        panic::resume_unwind(Box::new(value));
    }
}

macro_rules! level {
    ($attribute:meta, $name:ident, $next:ident) => {
        #[$attribute]
        fn $name(value: u32) {
            let _guard = Guard;
            $next(value);
            black_box(value);
        }
    };
}

// `-Zinline-mir=no` leaves the inlining of this chain to GCC.
level!(inline(always), inlined_1, thrower);
level!(inline(always), inlined_2, inlined_1);
level!(inline(always), inlined_3, inlined_2);
level!(inline(always), inlined_4, inlined_3);

level!(inline(never), outlined_1, thrower);
level!(inline(never), outlined_2, outlined_1);
level!(inline(never), outlined_3, outlined_2);
level!(inline(never), outlined_4, outlined_3);

fn report(name: &str, result: std::thread::Result<()>) {
    let caught = if result.is_err() { "caught" } else { "not caught" };
    println!("{name}: {caught}, {} drops", DROPS.swap(0, Ordering::Relaxed));
}

fn main() {
    report("inlined", panic::catch_unwind(|| inlined_4(1)));
    report("outlined", panic::catch_unwind(|| outlined_4(1)));
}
