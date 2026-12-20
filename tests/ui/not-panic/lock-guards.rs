// Depending on the target, rustc may trace the `UnwindSafe` failure to different internal types.
//@ dont-check-compiler-stderr

#![feature(mapped_lock_guards, nonpoison_mutex, nonpoison_rwlock, sync_nonpoison)]

use std::panic::UnwindSafe;
use std::sync::{self, nonpoison};

fn assert<T: UnwindSafe>() {}

fn main() {
    assert::<sync::MappedMutexGuard<'static, u8>>(); //~ ERROR E0277
    assert::<sync::MappedRwLockWriteGuard<'static, u8>>(); //~ ERROR E0277
    assert::<nonpoison::MappedMutexGuard<'static, u8>>(); //~ ERROR E0277
    assert::<nonpoison::MappedRwLockWriteGuard<'static, u8>>(); //~ ERROR E0277

    assert::<nonpoison::MutexGuard<'static, u8>>(); //~ ERROR E0277
    assert::<nonpoison::RwLockWriteGuard<'static, u8>>(); //~ ERROR E0277
    assert::<&nonpoison::MutexGuard<'static, u8>>(); //~ ERROR E0277
    assert::<&nonpoison::RwLockWriteGuard<'static, u8>>(); //~ ERROR E0277
}
