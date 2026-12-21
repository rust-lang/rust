#![feature(mapped_lock_guards, nonpoison_mutex, nonpoison_rwlock, sync_nonpoison)]

use std::cell::Cell;
use std::sync::{self, nonpoison};

// NB: sync::MutexGuard is covered by async-await/issues/issue-67893.rs and sync/mutexguard-sync.rs.

fn main() {
    fn assert_send<T: Send>() {}

    assert_send::<sync::RwLockReadGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<sync::RwLockWriteGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<sync::MappedMutexGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<sync::MappedRwLockReadGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<sync::MappedRwLockWriteGuard<'static, u8>>(); //~ ERROR E0277

    assert_send::<nonpoison::MutexGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<nonpoison::RwLockReadGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<nonpoison::RwLockWriteGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<nonpoison::MappedMutexGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<nonpoison::MappedRwLockReadGuard<'static, u8>>(); //~ ERROR E0277
    assert_send::<nonpoison::MappedRwLockWriteGuard<'static, u8>>(); //~ ERROR E0277

    // `Cell<u8>` is `Send` but not `Sync`.
    fn assert_sync<T: Sync>() {}

    assert_sync::<sync::RwLockReadGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<sync::RwLockWriteGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<sync::MappedMutexGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<sync::MappedRwLockReadGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<sync::MappedRwLockWriteGuard<'static, Cell<u8>>>(); //~ ERROR E0277

    assert_sync::<nonpoison::MutexGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<nonpoison::RwLockReadGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<nonpoison::RwLockWriteGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<nonpoison::MappedMutexGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<nonpoison::MappedRwLockReadGuard<'static, Cell<u8>>>(); //~ ERROR E0277
    assert_sync::<nonpoison::MappedRwLockWriteGuard<'static, Cell<u8>>>(); //~ ERROR E0277
}
