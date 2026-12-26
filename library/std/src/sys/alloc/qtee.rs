/// The safety of this allocator completely depends [`qsee_malloc`] allocation
/// boundaries. Currently the target aligns to [`MIN_ALIGN`]. This can be
/// completely removed and replaced with only aligned_malloc if needed by future
/// targets. Although I don't see cache line size ever reducing so this should
/// always be fine :)
use libc::{qsee_free, qsee_malloc};

use super::MIN_ALIGN;
use crate::alloc::Layout;
use crate::ptr::NonNull;

const WORD_SIZE: usize = core::mem::size_of::<usize>();

/// Assumes the expression to hint to the optimizer.
///
/// Will assert if expression is false on debug module
/// and will cause undefined behavior in release mode.
macro_rules! assume {
    ($e:expr) => {
        debug_assert!($e);
        if !($e) {
            #[allow(unused_unsafe)]
            unsafe {
                core::hint::unreachable_unchecked();
            }
        }
    };
}

/// `qsee_malloc` is declared with a `size_t`, but QTEE's `memheap_lite`
/// truncates the request to a 32-bit `unsigned int`. A request larger than
/// `c_uint::MAX` would return no error to the caller giving the impression, the original
/// request size was granted. Reject it here so the allocation fails instead.
#[inline]
fn check_size(size: usize) -> *mut u8 {
    if size > core::ffi::c_uint::MAX as usize {
        return crate::ptr::null_mut();
    }
    // Safety: `qsee_malloc` is callable with any size; `size` now round-trips
    // through the C `unsigned int` parameter without truncation.
    unsafe { qsee_malloc(size).cast() }
}

/// Aligned allocation for chunks that have an alignment greater than
/// [`MIN_ALIGN`].
///
/// We atmost need (size + align - 1) to get a pointer where we can hold aligned
/// `size`. We also need an extra metadata (sizeof(void*)) __It makes more sense
/// to hold the pointer here rather than an offset etc because we're anyway
/// going to be wasting a few bytes as we're guaranteed [`MIN_ALIGN`] alignment by
/// [`qsee_malloc`]. So we need a total of (size + sizeof(void*) + align - 1)
/// to align (size+sizeof(void*))
unsafe fn aligned_alloc(size: usize, align: usize) -> Option<NonNull<*mut u8>> {
    unsafe {
        let reqd_offset = align.checked_add(WORD_SIZE - 1)?;
        let ptr = check_size(size.checked_add(reqd_offset)?);
        if ptr.is_null() {
            return None;
        }

        let ptr_aligned = ptr.with_addr((ptr.addr() + reqd_offset) & (!(align - 1)));
        // Safety: There is at least a word of space before `ptr_aligned`
        let ptr_metadata = ptr_aligned.cast::<usize>().offset(-1);
        *ptr_metadata = ptr.addr();

        core::mem::transmute(ptr_aligned)
    }
}

#[inline]
unsafe fn aligned_free(ptr: *mut u8) {
    unsafe {
        let actual_ptr = *ptr.cast::<usize>().offset(-1);
        qsee_free(ptr.with_addr(actual_ptr).cast());
    }
}

#[inline]
pub unsafe fn alloc(layout: Layout) -> *mut u8 {
    assume!(layout.size() != 0);

    if layout.align() <= MIN_ALIGN {
        check_size(layout.size())
    } else {
        assume!(layout.align().is_power_of_two());
        // Safety: This is safe as transmuting a None pointer MUST return null_mut().
        unsafe { core::mem::transmute(aligned_alloc(layout.size(), layout.align())) }
    }
}

#[inline]
pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
    assume!(!ptr.is_null());
    assume!(layout.size() != 0);

    if layout.align() <= MIN_ALIGN {
        unsafe {
            qsee_free(ptr.cast());
        }
    } else {
        unsafe {
            assume!(layout.align().is_power_of_two());
            aligned_free(ptr);
        }
    }
}

#[inline]
pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    // SAFETY: this is just a `pub` wrapper.
    unsafe { super::realloc_fallback(ptr, layout, new_size) }
}
