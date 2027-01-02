use crate::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use crate::sync::atomic::{Atomic, AtomicU32};

// CellOS LV2 encodes the kernel object class in the MSB of
// every handle (SYS_MUTEX_OBJECT = 0x85, SYS_SEMAPHORE_OBJECT = 0x96).
//
// Valid handles thus look like: 0x85xxxxxx / 0x96xxxxxx.
const UNINIT: u32 = 0;
const INITIALIZING: u32 = u32::MAX;

pub struct Mutex {
    id: Atomic<u32>,
}

impl Mutex {
    #[inline]
    pub const fn new() -> Mutex {
        Mutex { id: AtomicU32::new(UNINIT) }
    }

    fn raw_id(&self) -> u32 {
        let id = self.id.load(Acquire);
        if id != UNINIT && id != INITIALIZING {
            return id;
        }
        self.init_slow()
    }

    #[cold]
    fn init_slow(&self) -> u32 {
        loop {
            match self.id.compare_exchange(UNINIT, INITIALIZING, Acquire, Acquire) {
                Ok(_) => {
                    let attr = ps3_sys::raw::SysMutexAttribute {
                        protocol: ps3_sys::raw::SYS_SYNC_PRIORITY,
                        recursive: ps3_sys::raw::SYS_SYNC_NOT_RECURSIVE,
                        pshared: ps3_sys::raw::SYS_SYNC_NOT_PROCESS_SHARED,
                        adaptive: ps3_sys::raw::SYS_SYNC_NOT_ADAPTIVE,
                        ipc_key: 0,
                        flags: 0,
                        reserved: 0,
                        name: *b"rustmtx\0",
                    };
                    let mut id: u32 = 0;
                    let ret = unsafe { ps3_sys::raw::sys_mutex_create(&mut id, &attr) };
                    if ret != ps3_sys::error::CELL_OK {
                        self.id.store(UNINIT, Release);
                        panic!("sys_mutex_create failed: {:#010x}", ret as u32);
                    }
                    self.id.store(id, Release);
                    return id;
                }
                Err(INITIALIZING) => unsafe {
                    ps3_sys::raw::sys_ppu_thread_yield();
                },
                Err(id) => return id,
            }
        }
    }

    #[inline]
    pub fn lock(&self) {
        let id = self.raw_id();
        let ret = unsafe { ps3_sys::raw::sys_mutex_lock(id, 0) };
        assert_eq!(ret, ps3_sys::error::CELL_OK);
    }

    #[inline]
    pub unsafe fn unlock(&self) {
        let id = self.id.load(Relaxed);
        assert!(id != UNINIT && id != INITIALIZING);
        let ret = unsafe { ps3_sys::raw::sys_mutex_unlock(id) };
        assert_eq!(ret, ps3_sys::error::CELL_OK);
    }

    #[inline]
    pub fn try_lock(&self) -> bool {
        let id = self.raw_id();
        unsafe { ps3_sys::raw::sys_mutex_trylock(id) == ps3_sys::error::CELL_OK }
    }
}

impl Drop for Mutex {
    fn drop(&mut self) {
        let id = *self.id.get_mut();
        if id != UNINIT && id != INITIALIZING {
            let ret = unsafe { ps3_sys::raw::sys_mutex_destroy(id) };
            debug_assert_eq!(ret, ps3_sys::error::CELL_OK);
        }
    }
}
