use crate::pin::Pin;
use crate::sync::atomic::Ordering::{Acquire, Release};
use crate::sync::atomic::{Atomic, AtomicI8, AtomicU32};
use crate::time::Duration;

// CellOS LV2 encodes the kernel object class in the MSB of
// every handle (SYS_MUTEX_OBJECT = 0x85, SYS_SEMAPHORE_OBJECT = 0x96).
//
// Valid handles thus look like: 0x85xxxxxx / 0x96xxxxxx.
const UNINIT: u32 = 0;
const INITIALIZING: u32 = u32::MAX;

const NOTIFIED: i8 = 1;
const EMPTY: i8 = 0;
const PARKED: i8 = -1;

pub struct Parker {
    state: Atomic<i8>,
    sem: Atomic<u32>,
}

impl Parker {
    pub unsafe fn new_in_place(parker: *mut Parker) {
        unsafe {
            parker.write(Parker { state: AtomicI8::new(EMPTY), sem: AtomicU32::new(UNINIT) });
        }
    }

    fn sem_id(&self) -> u32 {
        let id = self.sem.load(Acquire);
        if id != UNINIT && id != INITIALIZING {
            return id;
        }
        self.init_sem()
    }

    #[cold]
    fn init_sem(&self) -> u32 {
        loop {
            match self.sem.compare_exchange(UNINIT, INITIALIZING, Acquire, Acquire) {
                Ok(_) => {
                    let attr = ps3_sys::raw::SysSemaphoreAttribute {
                        protocol: ps3_sys::raw::SYS_SYNC_PRIORITY,
                        pshared: ps3_sys::raw::SYS_SYNC_NOT_PROCESS_SHARED,
                        ipc_key: 0,
                        flags: 0,
                        reserved: 0,
                        name: *b"rustprk\0",
                    };
                    let mut id: u32 = 0;
                    let ret = unsafe { ps3_sys::raw::sys_semaphore_create(&mut id, &attr, 0, 1) };
                    if ret != ps3_sys::error::CELL_OK {
                        self.sem.store(UNINIT, Release);
                        panic!("sys_semaphore_create failed: {:#010x}", ret as u32);
                    }
                    self.sem.store(id, Release);
                    return id;
                }
                Err(INITIALIZING) => unsafe {
                    ps3_sys::raw::sys_ppu_thread_yield();
                },
                Err(id) => return id,
            }
        }
    }

    pub unsafe fn park(self: Pin<&Self>) {
        if self.state.fetch_sub(1, Acquire) == NOTIFIED {
            return;
        }

        let sem = self.sem_id();
        loop {
            let ret = unsafe { ps3_sys::raw::sys_semaphore_wait(sem, 0) };
            assert_eq!(ret, ps3_sys::error::CELL_OK);

            if self.state.compare_exchange(NOTIFIED, EMPTY, Acquire, Acquire).is_ok() {
                return;
            }
        }
    }

    pub unsafe fn park_timeout(self: Pin<&Self>, timeout: Duration) {
        if timeout.is_zero() {
            let _ = self.state.compare_exchange(NOTIFIED, EMPTY, Acquire, Acquire);
            return;
        }

        if self.state.fetch_sub(1, Acquire) == NOTIFIED {
            return;
        }

        let sem = self.sem_id();
        let usecs = u64::try_from(timeout.as_micros()).unwrap_or(u64::MAX).max(1);
        let ret = unsafe { ps3_sys::raw::sys_semaphore_wait(sem, usecs) };

        assert!(ret == ps3_sys::error::CELL_OK || ret == ps3_sys::error::CELL_ETIMEDOUT);

        let state = self.state.swap(EMPTY, Acquire);
        if state == NOTIFIED && ret == ps3_sys::error::CELL_ETIMEDOUT {
            // If we're here, `unpark` raced with the timeout:
            // it observed `PARKED`, transitioned `state` to `NOTIFIED`,
            // and will post (or has posted) a wakeup token to `sem`.
            //
            // We will drain that token so it cannot cause a spurious wakeup on
            // a subsequent `park`. This cannot block indefinitely because `unpark`
            // is guaranteed to post once it observes `PARKED`.
            let _ = unsafe { ps3_sys::raw::sys_semaphore_wait(sem, 0) };
        }
    }

    pub fn unpark(self: Pin<&Self>) {
        if self.state.swap(NOTIFIED, Release) == PARKED {
            let sem = self.sem_id();
            // Ignore CELL_EBUSY if a wakeup token is already pending on the semaphore.
            let _ = unsafe { ps3_sys::raw::sys_semaphore_post(sem, 1) };
        }
    }
}

impl Drop for Parker {
    fn drop(&mut self) {
        let id = *self.sem.get_mut();
        if id != UNINIT && id != INITIALIZING {
            let _ = unsafe { ps3_sys::raw::sys_semaphore_destroy(id) };
        }
    }
}
