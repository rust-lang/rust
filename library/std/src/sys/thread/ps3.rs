use crate::cell::Cell;
use crate::ffi::CStr;
use crate::num::NonZero;
use crate::sync::Arc;
use crate::sync::atomic::Ordering::{Acquire, Release};
use crate::sync::atomic::{Atomic, AtomicU64};
use crate::thread::ThreadInit;
use crate::time::Duration;
use crate::{io, ptr};

// CellOS default PPU thread priority (matches primary thread priority 1001).
const DEFAULT_PRIORITY: i32 = 1001;
const MUL_STACK_SIZE: usize = 4 * 1024;
const MIN_STACK_SIZE: usize = 16 * 1024;
pub const DEFAULT_MIN_STACK_SIZE: usize = 64 * 1024;

// LV2 syscall slot 42 (`sys_ppu_thread_get_id`) is unimplemented (`CELL_ENOSYS`);
// the working `sys_ppu_thread_get_id` is a user-mode export in `sysPrxForUser`
// (from the `liblv2.sprx` library) that reads Sony's CRT `r13` TLS block.
//
// Since `std` uses pure LV2 syscalls and owns `r13` for its own TLS table,
// we stash the PPU thread ID returned by `sys_ppu_thread_create` in TLS on thread startup.
//
// For more info:
// <https://www.psdevwiki.com/ps3/LV2_Functions_and_Syscalls#sys_ppu_thread_Syscalls>
crate::thread_local! {
    static CURRENT_TID: Cell<u64> = const { Cell::new(0) };
}

struct ThreadStartPayload {
    init: Box<ThreadInit>,
    tid: Arc<Atomic<u64>>,
}

pub struct Thread {
    id: u64,
}

impl Thread {
    // unsafe: see thread::Builder::spawn_unchecked for safety requirements
    pub unsafe fn new(stack: usize, init: Box<ThreadInit>) -> io::Result<Thread> {
        let tid_cell = Arc::new(AtomicU64::new(0));

        // LV2 requires stack size to be a multiple of 4 KiB and at least 4 KiB.
        let stack_size = stack
            .max(MIN_STACK_SIZE)
            .checked_next_multiple_of(MUL_STACK_SIZE)
            .ok_or_else(|| io::Error::from_raw_os_error(ps3_sys::error::CELL_EINVAL))?;

        let payload =
            Box::into_raw(Box::new(ThreadStartPayload { init, tid: Arc::clone(&tid_cell) }));

        let entry = thread_start_descriptor();
        let mut tid: u64 = 0;

        let ret = unsafe {
            ps3_sys::sys_ppu_thread_create(
                &mut tid,
                entry,
                payload.expose_provenance() as u64,
                DEFAULT_PRIORITY,
                stack_size,
                ps3_sys::raw::SYS_PPU_THREAD_CREATE_JOINABLE,
                c"rust".as_ptr().cast::<u8>(),
            )
        };

        if ret != ps3_sys::error::CELL_OK {
            // SAFETY: thread failed to start, so we reclaim the leaked Box.
            drop(unsafe { Box::from_raw(payload) });
            return Err(io::Error::from_raw_os_error(ret));
        }

        tid_cell.store(tid, Release);
        Ok(Thread { id: tid })
    }

    pub fn join(self) {
        let mut retval: u64 = 0;
        let ret = unsafe { ps3_sys::raw::sys_ppu_thread_join(self.id, &mut retval) };
        crate::mem::forget(self);
        assert_eq!(ret, ps3_sys::error::CELL_OK, "failed to join PPU thread: {:#010x}", ret as u32);
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        let _ = unsafe { ps3_sys::raw::sys_ppu_thread_detach(self.id) };
    }
}

/// Builds a static CellOS compact function descriptor `[entry_u32, toc_u32]`
/// from the 64-bit ELFv1 OPD of `thread_start`.
fn thread_start_descriptor() -> u64 {
    static DESC: Atomic<u64> = AtomicU64::new(0);
    if DESC.load(Acquire) == 0 {
        let opd = thread_start as *const u64;
        let (entry, toc) = unsafe { (opd.read() as u32, opd.add(1).read() as u32) };
        // Big-endian PPU layout: high 32 bits = entry (+0), low 32 bits = toc (+4).
        let packed = (u64::from(entry) << 32) | u64::from(toc);
        let _ = DESC.compare_exchange(0, packed, Release, Acquire);
    }
    (&raw const DESC).addr() as u64
}

#[inline(never)]
fn run_thread_main(init: Box<ThreadInit>) {
    let rust_start = init.init();
    rust_start();
}

unsafe extern "C" fn thread_start(arg: u64) -> ! {
    let payload: *mut ThreadStartPayload = ptr::with_exposed_provenance_mut(arg as usize);
    let ThreadStartPayload { init, tid } = *unsafe { Box::from_raw(payload) };

    // Wait for parent to publish our PPU thread ID before running user code.
    let mut yielded = 0u32;
    let my_tid = loop {
        let id = tid.load(Acquire);
        if id != 0 {
            break id;
        }

        if yielded < 5 {
            yield_now();
            yielded = yielded.saturating_add(1);
        } else {
            ps3_sys::sys_timer_usleep(100)
        }
    };
    drop(tid);
    CURRENT_TID.with(|c| c.set(my_tid));

    // Keep thread execution in a non-inlined frame so allocations drop before TLS cleanup.
    run_thread_main(init);

    unsafe {
        crate::sys::thread_local::key::destroy_tls();
        ps3_sys::sys_ppu_thread_exit(0);
    }

    loop {}
}

pub fn available_parallelism() -> io::Result<NonZero<usize>> {
    // Cell Broadband Engine PPU has 2 hardware threads (SMT).
    Ok(NonZero::new(2).unwrap())
}

pub fn sleep(dur: Duration) {
    let mut remaining = dur.as_micros();
    while remaining > 0 {
        let chunk = u64::try_from(remaining).unwrap_or(u64::MAX);
        ps3_sys::sys_timer_usleep(chunk);
        remaining -= u128::from(chunk);
    }
}

pub fn yield_now() {
    unsafe {
        ps3_sys::raw::sys_ppu_thread_yield();
    }
}

pub fn set_name(name: &CStr) {
    let tid = CURRENT_TID.with(|c| c.get());
    if tid != 0 {
        // LV2 thread names are up to 27 chars + NUL.
        let _ = unsafe { ps3_sys::raw::sys_ppu_thread_rename(tid, name.as_ptr().cast::<u8>()) };
    }
}
