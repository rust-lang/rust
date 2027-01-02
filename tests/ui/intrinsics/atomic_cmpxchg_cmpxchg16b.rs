//@ only-x86_64
//@ build-fail
//@ ignore-backends: gcc
#![feature(core_intrinsics)]

use std::intrinsics::AtomicOrdering;

fn main() {
    let mut x = 0i128;
    unsafe {
        std::intrinsics::atomic_cxchg::<
            i128,
            { AtomicOrdering::SeqCst },
            { AtomicOrdering::SeqCst },
        >(
            &raw mut x, 0, 0,
        );
        //~^^^ERROR: cmpxchg16b
    }
}
