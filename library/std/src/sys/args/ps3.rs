//! Command-line arguments captured from CellOS `_start(argc, argv)`.

pub use super::common::Args;
use crate::ffi::{CStr, OsString};
use crate::ptr;
use crate::sync::atomic::Ordering::{Acquire, Release};
use crate::sync::atomic::{Atomic, AtomicIsize, AtomicPtr};

static ARGC: Atomic<isize> = AtomicIsize::new(0);
static ARGV: Atomic<*mut *const u8> = AtomicPtr::new(ptr::null_mut());

pub unsafe fn init(argc: isize, argv: *const *const u8) {
    if argc > 0 && !argv.is_null() {
        ARGV.store(argv.cast_mut(), Release);
        ARGC.store(argc, Release);
    }
}

pub fn args() -> Args {
    let argc = ARGC.load(Acquire);
    let argv = ARGV.load(Acquire);
    if argc <= 0 || argv.is_null() {
        return Args::new(Vec::new());
    }

    let count = argc as usize;
    let mut result = Vec::with_capacity(count);
    for i in 0..count {
        let ptr = unsafe { argv.add(i).read() };
        if ptr.is_null() {
            break;
        }
        let bytes = unsafe { CStr::from_ptr(ptr.cast()) }.to_bytes().to_vec();
        // SAFETY: PS3 uses byte-backed OsString (sys/os_str/bytes.rs).
        result.push(unsafe { OsString::from_encoded_bytes_unchecked(bytes) });
    }

    Args::new(result)
}
