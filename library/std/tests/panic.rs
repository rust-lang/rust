//! Checks which standard library types implement [`UnwindSafe`] and [`RefUnwindSafe`].

#![cfg_attr(any(unix, windows), feature(mapped_lock_guards, nonpoison_rwlock, sync_nonpoison))]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque};
use std::panic::{AssertUnwindSafe, RefUnwindSafe, UnwindSafe};
use std::rc::Rc;
use std::sync::{self, Arc};

struct Foo {
    _a: i32,
}

// `assert::<T>()` checks `T: UnwindSafe`, and `assert::<&T>()` checks `T: RefUnwindSafe`.
fn assert<T: UnwindSafe + ?Sized>() {}

#[test]
fn panic_safety_traits() {
    assert::<i32>();
    assert::<&i32>();
    assert::<*mut i32>();
    assert::<*const i32>();
    assert::<usize>();

    assert::<str>();
    assert::<&str>();
    assert::<String>();

    assert::<Foo>();
    assert::<&Foo>();

    trait Trait: UnwindSafe {}
    assert::<Box<dyn Trait>>();
}

#[test]
fn panic_safety_traits_assert_unwind_safe() {
    wrapper_accepts_any_payload::<&mut u8>();
    wrapper_accepts_any_payload::<&Cell<u8>>();

    fn wrapper_accepts_any_payload<T>() {
        assert::<AssertUnwindSafe<T>>();
        assert::<&AssertUnwindSafe<T>>();
        assert::<Rc<AssertUnwindSafe<T>>>();
        assert::<Arc<AssertUnwindSafe<T>>>();
    }
}

#[test]
fn panic_safety_traits_containers() {
    containers_preserve_unwind_safety::<i32>();
    containers_preserve_unwind_safety::<Cell<u8>>();

    fn containers_preserve_unwind_safety<T: UnwindSafe>() {
        assert::<Box<T>>();
        assert::<Cell<T>>();
        assert::<RefCell<T>>();

        assert::<Vec<T>>();
        assert::<VecDeque<T>>();
        assert::<BinaryHeap<T>>();
        assert::<HashMap<T, T>>();
        assert::<HashSet<T>>();
    }

    // The helper above requires `T: Sized`, so check these separately.
    assert::<Box<[u8]>>();
    assert::<Rc<[u8]>>();
    assert::<Arc<[u8]>>();

    // These containers are `UnwindSafe` as long as their contents are `RefUnwindSafe`.
    // Note that `&mut u8` is `RefUnwindSafe` even though it is `!UnwindSafe`.
    assert::<Rc<&mut u8>>();
    assert::<Arc<&mut u8>>();
    assert::<BTreeSet<&mut u8>>();
    assert::<BTreeMap<&mut u8, &mut u8>>();

    // `LinkedList<T>` is `UnwindSafe` only if `T` implements both `UnwindSafe` and `RefUnwindSafe`.
    assert::<LinkedList<i32>>();
}

#[test]
fn panic_safety_traits_container_references() {
    containers_preserve_ref_unwind_safety::<i32>();
    containers_preserve_ref_unwind_safety::<&mut u8>();

    fn containers_preserve_ref_unwind_safety<T: RefUnwindSafe>() {
        assert::<&Box<T>>();
        assert::<&Rc<T>>();
        assert::<&Arc<T>>();

        assert::<&Vec<T>>();
        assert::<&VecDeque<T>>();
        assert::<&LinkedList<T>>();
        assert::<&BinaryHeap<T>>();
        assert::<&HashMap<T, T>>();
        assert::<&HashSet<T>>();
        assert::<&BTreeMap<T, T>>();
        assert::<&BTreeSet<T>>();
    }
}

#[test]
fn panic_safety_traits_poisoning_locks() {
    poisoning_locks_accept_any_payload::<&mut u8>();
    poisoning_locks_accept_any_payload::<Cell<u8>>();
    poisoning_locks_accept_any_payload::<&Cell<u8>>();

    fn poisoning_locks_accept_any_payload<T: ?Sized>() {
        assert::<sync::Mutex<T>>();
        assert::<sync::RwLock<T>>();
        assert::<&sync::Mutex<T>>();
        assert::<&sync::RwLock<T>>();

        // Unlike nonpoisoning locks, poisoning locks implement `RefUnwindSafe` for every `T`, so
        // their mutex/write guards are `RefUnwindSafe` even though `Cell<u8>` is not.
        assert::<sync::MutexGuard<'_, T>>();
        assert::<sync::RwLockWriteGuard<'_, T>>();
        assert::<&sync::MutexGuard<'_, T>>();
        assert::<&sync::RwLockWriteGuard<'_, T>>();
    }

    // Both checks fail on `no_threads` because the read guard borrows a lock containing a `Cell`.
    // See https://github.com/rust-lang/rust/issues/154517.
    #[cfg(any(unix, windows))]
    {
        assert::<sync::RwLockReadGuard<'_, u8>>();
        assert::<&sync::RwLockReadGuard<'_, u8>>();
    }
}

#[test]
#[cfg(any(unix, windows))]
fn panic_safety_traits_unstable_lock_guards() {
    use std::sync::nonpoison;

    assert::<sync::MappedRwLockReadGuard<'_, u8>>();
    assert::<nonpoison::RwLockReadGuard<'_, u8>>();
    assert::<nonpoison::MappedRwLockReadGuard<'_, u8>>();

    assert::<&sync::MappedRwLockReadGuard<'_, u8>>();
    assert::<&nonpoison::RwLockReadGuard<'_, u8>>();
    assert::<&nonpoison::MappedRwLockReadGuard<'_, u8>>();

    // For mapped mutex and write guards, only the shared reference is `UnwindSafe`.
    // `tests/ui/not-panic/lock-guards.rs` checks that the guards themselves are `!UnwindSafe`.
    assert::<&sync::MappedRwLockWriteGuard<'_, u8>>();
    assert::<&nonpoison::MappedRwLockWriteGuard<'_, u8>>();

    // On Windows 7, the platform mutex stores its `SRWLOCK` in an `UnsafeCell`. Both mapped
    // mutex guards borrow that mutex, so even shared references to them are `!UnwindSafe`.
    // See https://github.com/rust-lang/rust/issues/154517 for the same issue on WebAssembly.
    #[cfg(not(target_vendor = "win7"))]
    {
        assert::<&sync::MappedMutexGuard<'_, u8>>();
        assert::<&nonpoison::MappedMutexGuard<'_, u8>>();
    }
}
