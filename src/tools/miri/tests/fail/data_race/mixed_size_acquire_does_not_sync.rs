//@compile-flags: -Zmiri-deterministic-concurrency

use std::cell::UnsafeCell;
use std::sync::atomic::Ordering::*;
use std::sync::atomic::{AtomicU8, AtomicU16};
use std::thread;

#[repr(C, align(2))]
struct X(UnsafeCell<[u8; 2]>);

unsafe impl Sync for X {}

fn main() {
    let xs = X(UnsafeCell::new([0, 0]));
    thread::scope(|s| {
        let _t0 = s.spawn(|| unsafe {
            let p = &raw const xs as *mut u8;
            AtomicU8::from_ptr(p).store(1, Release);
            0u8
        });
        let _t1 = s.spawn(|| unsafe {
            let p = &raw const xs as *mut u8;
            if AtomicU8::from_ptr(p).load(Relaxed) == 1 {
                // If this reads-from the store in t0 then that adds a happens-before so it
                // could be argue to have synchronized with the store and therefore it's not a race.
                // But we don't want to allow such synchronization.
                return Some(AtomicU16::from_ptr(p as *mut u16).load(Acquire));
                //~^ERROR: /Race condition detected between \(1\) 1-byte atomic store .* and \(2\) 2-byte atomic load/
            }
            None
        });
    });
}
