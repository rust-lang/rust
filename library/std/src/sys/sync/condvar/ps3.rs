//! Condition variable backed by a user-space FIFO waiter queue and `Parker`.

use crate::cell::UnsafeCell;
use crate::mem::MaybeUninit;
use crate::pin::Pin;
use crate::ptr::NonNull;
use crate::sys::sync::{Mutex, Parker};
use crate::time::{Duration, Instant};

struct QueueLock {
    lock: Mutex,
    queue: UnsafeCell<WaiterQueue>,
}

unsafe impl Send for QueueLock {}
unsafe impl Sync for QueueLock {}

impl QueueLock {
    const fn new() -> Self {
        Self { lock: Mutex::new(), queue: UnsafeCell::new(WaiterQueue::new()) }
    }

    #[inline]
    fn with<R>(&self, f: impl FnOnce(&mut WaiterQueue) -> R) -> R {
        self.lock.lock();

        struct Unlock<'a>(&'a Mutex);
        impl Drop for Unlock<'_> {
            fn drop(&mut self) {
                unsafe { self.0.unlock() };
            }
        }

        let _guard = Unlock(&self.lock);

        // SAFETY: mutual exclusion is guaranteed by `self.locked`.
        f(unsafe { &mut *self.queue.get() })
    }
}

struct Waiter {
    parker: Parker,
    queued: bool,
    prev: Option<NonNull<Waiter>>,
    next: Option<NonNull<Waiter>>,
}

struct WaiterQueue {
    head: Option<NonNull<Waiter>>,
    tail: Option<NonNull<Waiter>>,
}

impl WaiterQueue {
    const fn new() -> Self {
        Self { head: None, tail: None }
    }

    /// # Safety
    /// `node` must be valid, unqueued, and remain pinned until removed from `self`.
    unsafe fn push_back(&mut self, node: NonNull<Waiter>) {
        let waiter = node.as_ptr();
        debug_assert!(unsafe { !(*waiter).queued });

        unsafe {
            (*waiter).queued = true;
            (*waiter).prev = self.tail;
            (*waiter).next = None;
        }

        if let Some(tail) = self.tail {
            unsafe {
                (*tail.as_ptr()).next = Some(node);
            }
        } else {
            self.head = Some(node);
        }

        self.tail = Some(node);
    }

    /// Removes `node` if it is still queued. Returns `true` if it was removed.
    ///
    /// # Safety
    /// `node` must be a valid pointer previously inserted into `self`.
    unsafe fn remove(&mut self, node: NonNull<Waiter>) -> bool {
        let waiter = node.as_ptr();
        unsafe {
            if !(*waiter).queued {
                return false;
            }
        }

        match unsafe { ((*waiter).prev, (*waiter).next) } {
            (Some(prev), Some(next)) => {
                unsafe {
                    (*(prev.as_ptr())).next = Some(next);
                }
                unsafe {
                    (*(next.as_ptr())).prev = Some(prev);
                }
            }
            (None, Some(next)) => {
                self.head = Some(next);
                unsafe {
                    (*(next.as_ptr())).prev = None;
                }
            }
            (Some(prev), None) => {
                unsafe {
                    (*(prev.as_ptr())).next = None;
                }
                self.tail = Some(prev);
            }
            (None, None) => {
                self.head = None;
                self.tail = None;
            }
        }

        unsafe {
            (*waiter).prev = None;
            (*waiter).next = None;
            (*waiter).queued = false;
        }

        true
    }

    fn pop_front(&mut self) -> Option<NonNull<Waiter>> {
        let node = self.head?;
        let waiter = node.as_ptr();

        self.head = unsafe { (*waiter).next };
        if let Some(next) = unsafe { (*waiter).next } {
            unsafe {
                (*(next.as_ptr())).prev = None;
            }
        } else {
            self.tail = None;
        }

        unsafe {
            (*waiter).prev = None;
            (*waiter).next = None;
            (*waiter).queued = false;
        }

        Some(node)
    }
}

/// Initializes a pinned `Waiter` on the stack and drops it on scope exit.
struct StackWaiter {
    slot: MaybeUninit<Waiter>,
}

impl StackWaiter {
    unsafe fn init(slot: &mut MaybeUninit<Waiter>) -> NonNull<Waiter> {
        let ptr = slot.as_mut_ptr();
        unsafe {
            Parker::new_in_place(&raw mut (*ptr).parker);
            (&raw mut (*ptr).queued).write(false);
            (&raw mut (*ptr).prev).write(None);
            (&raw mut (*ptr).next).write(None);
            NonNull::new_unchecked(ptr)
        }
    }
}

impl Drop for StackWaiter {
    fn drop(&mut self) {
        // SAFETY: `StackWaiter` is always initialized via `StackWaiter::init`
        // before being dropped, and is always unlinked from the queue before
        // `wait` / `wait_timeout` returns.
        unsafe {
            self.slot.assume_init_drop();
        }
    }
}

pub struct Condvar {
    waiters: QueueLock,
}

impl Condvar {
    #[inline]
    pub const fn new() -> Condvar {
        Condvar { waiters: QueueLock::new() }
    }

    pub fn notify_one(&self) {
        self.waiters.with(|queue| {
            if let Some(node) = queue.pop_front() {
                // Unpark while holding the queue lock so the waiter cannot
                // observe `!queued` and destroy its stack frame before `unpark`
                // finishes.
                let parker = unsafe { Pin::new_unchecked(&(*node.as_ptr()).parker) };
                parker.unpark();
            }
        });
    }

    pub fn notify_all(&self) {
        self.waiters.with(|queue| {
            while let Some(node) = queue.pop_front() {
                let parker = unsafe { Pin::new_unchecked(&(*node.as_ptr()).parker) };
                parker.unpark();
            }
        });
    }

    pub unsafe fn wait(&self, mutex: &Mutex) {
        let mut storage = StackWaiter { slot: MaybeUninit::uninit() };
        let node = unsafe { StackWaiter::init(&mut storage.slot) };

        self.waiters.with(|queue| unsafe {
            queue.push_back(node);
        });

        unsafe { mutex.unlock() };

        loop {
            let parker = unsafe { Pin::new_unchecked(&(*node.as_ptr()).parker) };
            unsafe { parker.park() };
            let done = self.waiters.with(|_| unsafe { !(*node.as_ptr()).queued });
            if done {
                break;
            }
        }

        mutex.lock();
    }

    pub unsafe fn wait_timeout(&self, mutex: &Mutex, dur: Duration) -> bool {
        if dur.is_zero() {
            return false;
        }
        let deadline = Instant::now().checked_add(dur);

        let mut storage = StackWaiter { slot: MaybeUninit::uninit() };
        let node = unsafe { StackWaiter::init(&mut storage.slot) };

        self.waiters.with(|queue| unsafe {
            queue.push_back(node);
        });

        unsafe { mutex.unlock() };

        let notified = loop {
            let rem = match deadline {
                Some(dl) => dl.checked_duration_since(Instant::now()),
                None => Some(dur),
            };
            if let Some(rem) = rem
                && !rem.is_zero()
            {
                let parker = unsafe { Pin::new_unchecked(&(*node.as_ptr()).parker) };
                unsafe { parker.park_timeout(rem) };
            }

            let finished = self.waiters.with(|queue| unsafe {
                if !(*node.as_ptr()).queued {
                    // Dequeued by `notify_one` / `notify_all`.
                    Some(true)
                } else if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    // Timed out: unlink ourselves before releasing the lock.
                    let removed = queue.remove(node);
                    debug_assert!(removed);
                    Some(false)
                } else {
                    None
                }
            });

            if let Some(was_notified) = finished {
                break was_notified;
            }
        };

        mutex.lock();
        notified
    }
}
