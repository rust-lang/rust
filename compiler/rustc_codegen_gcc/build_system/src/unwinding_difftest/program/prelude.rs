#![allow(unused, unused_must_use, irrefutable_let_patterns)]
use std::cell::Cell;
use std::hint::black_box;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

thread_local! {
    static STEPS: Cell<i64> = const { Cell::new(0) };
    static PANIC_AT: Cell<i64> = const { Cell::new(-1) };
}

// Recording cannot unwind, so that destructors which only record cannot unwind either.
static LOG: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
/// The number of entries recorded, which exceeds the size of `LOG` when it overflows.
static LOG_LENGTH: AtomicUsize = AtomicUsize::new(0);
/// The number of entries already printed by `print_log`.
static LOG_PRINTED: AtomicUsize = AtomicUsize::new(0);

const STEP: u64 = 1;
const DROP: u64 = 2;
const PANICKING_DROP: u64 = 3;
const CAUGHT: u64 = 4;
const NOT_CAUGHT: u64 = 5;

/// Record an entry, packed as the kind in the high 32 bits and the id in the low 32 bits.
fn log(kind: u64, id: u32) {
    let index = LOG_LENGTH.fetch_add(1, Ordering::Relaxed);
    if let Some(entry) = LOG.get(index) {
        entry.store(kind << 32 | id as u64, Ordering::Relaxed);
    }
}

/// Print the entries recorded since the previous call.
fn print_log() {
    let recorded = LOG_LENGTH.load(Ordering::Relaxed).min(LOG.len());
    let already_printed = LOG_PRINTED.load(Ordering::Relaxed);
    LOG_PRINTED.store(recorded, Ordering::Relaxed);
    for entry in &LOG[already_printed..recorded] {
        let entry = entry.load(Ordering::Relaxed);
        let kind = entry >> 32;
        let id = entry as u32;
        match kind {
            STEP => println!("s{id}"),
            DROP => println!("d{id}"),
            PANICKING_DROP => println!("pd{id}"),
            CAUGHT => println!("c{id}:true"),
            NOT_CAUGHT => println!("c{id}:false"),
            _ => unreachable!(),
        }
    }
}

fn step(id: u32) {
    log(STEP, id);
    let now = STEPS.with(|steps| {
        steps.set(steps.get() + 1);
        steps.get()
    });
    if now == PANIC_AT.with(Cell::get) {
        panic!("p{id}");
    }
}

struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        log(DROP, self.0);
    }
}

/// A destructor that can itself panic, which also unwinds out of drop glue.
struct P(u32);

impl Drop for P {
    fn drop(&mut self) {
        log(PANICKING_DROP, self.0);
        step(self.0);
    }
}

enum E {
    A(D),
    B(D, D),
    C,
}

struct Fields {
    first: D,
    middle: P,
    last: D,
}

trait Named {
    fn name(&self) -> u32;
}

impl Named for D {
    fn name(&self) -> u32 {
        self.0
    }
}

fn cond(value: bool) -> bool {
    black_box(value)
}
