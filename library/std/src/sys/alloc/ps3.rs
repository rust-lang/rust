use crate::alloc::Layout;
use crate::ptr;
use crate::sync::atomic::Ordering::{Acquire, Release};
use crate::sync::atomic::{Atomic, AtomicBool};

const PAGE_SIZE: usize = 64 * 1024;

static mut DLMALLOC: dlmalloc::Dlmalloc<Ps3Allocator> =
    dlmalloc::Dlmalloc::new_with_allocator(Ps3Allocator);

struct Ps3Allocator;

unsafe impl dlmalloc::Allocator for Ps3Allocator {
    fn alloc(&self, size: usize) -> (*mut u8, usize, u32) {
        let Some(aligned) = size.max(PAGE_SIZE).checked_next_multiple_of(PAGE_SIZE) else {
            return (ptr::null_mut(), 0, 0);
        };

        let Ok(alloc_size) = u32::try_from(aligned) else {
            return (ptr::null_mut(), 0, 0);
        };

        let mut addr: u32 = 0;

        let ret = unsafe {
            ps3_sys::raw::sys_memory_allocate(
                alloc_size,
                ps3_sys::raw::SYS_MEMORY_PAGE_SIZE_64K,
                &mut addr,
            )
        };

        if ret == ps3_sys::error::CELL_OK {
            (ptr::with_exposed_provenance_mut(addr as usize), aligned, 0)
        } else {
            (ptr::null_mut(), 0, 0)
        }
    }

    fn remap(&self, _ptr: *mut u8, _oldsize: usize, _newsize: usize, _can_move: bool) -> *mut u8 {
        ptr::null_mut()
    }

    fn free_part(&self, _ptr: *mut u8, _oldsize: usize, _newsize: usize) -> bool {
        false
    }

    fn free(&self, ptr: *mut u8, _size: usize) -> bool {
        let Ok(addr) = u32::try_from(ptr.addr()) else {
            return false;
        };

        unsafe { ps3_sys::raw::sys_memory_free(addr) == ps3_sys::error::CELL_OK }
    }

    fn can_release_part(&self, _flags: u32) -> bool {
        false
    }

    fn allocates_zeros(&self) -> bool {
        true
    }

    fn page_size(&self) -> usize {
        PAGE_SIZE
    }
}

struct SpinGuard;

static LOCKED: Atomic<bool> = AtomicBool::new(false);

fn lock() -> SpinGuard {
    while LOCKED.swap(true, Acquire) {
        unsafe {
            ps3_sys::raw::sys_ppu_thread_yield();
        }
    }
    SpinGuard
}

impl Drop for SpinGuard {
    fn drop(&mut self) {
        LOCKED.store(false, Release);
    }
}

#[inline]
pub unsafe fn alloc(layout: Layout) -> *mut u8 {
    let _guard = lock();
    unsafe { (&raw mut DLMALLOC).as_mut().unwrap().malloc(layout.size(), layout.align()) }
}

#[inline]
pub unsafe fn alloc_zeroed(layout: Layout) -> *mut u8 {
    let _guard = lock();
    unsafe { (&raw mut DLMALLOC).as_mut().unwrap().calloc(layout.size(), layout.align()) }
}

#[inline]
pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
    let _guard = lock();
    unsafe { (&raw mut DLMALLOC).as_mut().unwrap().free(ptr, layout.size(), layout.align()) }
}

#[inline]
pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    let _guard = lock();
    unsafe {
        (&raw mut DLMALLOC).as_mut().unwrap().realloc(ptr, layout.size(), layout.align(), new_size)
    }
}
