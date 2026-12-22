use core::alloc::{AllocError, Allocator, GlobalAlloc, Layout};
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use core::ffi::{c_int, c_void};
use core::hint::{likely, unlikely};
use core::ptr::{self, NonNull};
use core::sync::atomic::Ordering;

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
pub use crate::c_api::FnAnchor;
#[cfg(all(feature = "c-api", not(feature = "test-prefix")))]
pub use crate::c_api::{
    SIGMALLOC_C_ANCHOR, aligned_alloc, calloc, cfree, free, free_aligned_sized, free_sized, malloc,
    malloc_trim, malloc_usable_size, mallopt, memalign, posix_memalign, pvalloc, realloc,
    reallocarray, valloc,
};
#[cfg(feature = "test-prefix")]
pub use crate::c_api::{
    SIGMALLOC_C_ANCHOR, sk_aligned_alloc, sk_calloc, sk_cfree, sk_free, sk_free_aligned_sized,
    sk_free_sized, sk_malloc, sk_malloc_trim, sk_malloc_usable_size, sk_mallopt, sk_memalign,
    sk_posix_memalign, sk_pvalloc, sk_realloc, sk_reallocarray, sk_valloc,
};
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use crate::classes::LUT_MAX_SIZE;
use crate::classes::{
    CLASS_SIZES, MAX_ALLOC_SIZE, MAX_SLAB_CLASS_BYTES, MEDIUM_MAX_BYTES, NUM_CLASSES, SEG_SIZE,
    SLICE_SHIFT, SLICE_SIZE, TBIN_ACTIVE_MASK, TCACHE_CLASSES, class_for_size_small,
    is_naturally_aligned, lut_class, round_small_aligned, should_retain_on_shrink,
};
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use crate::large::large_usable_size;
use crate::large::{ReallocSource, alloc_large, free_large, realloc_medium_or_large};
use crate::os::{ARENA_BOUNDS, set_errno, slice_class_ptr};
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use crate::os::{ErrnoGuard, arena_maps, checked_round_up_pow2, page_size};
use crate::segment::max_zeroed_slab_bytes;
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use crate::slab::SlabPtr;
use crate::slab::{alloc_medium, alloc_slab_direct, free_arena_slow};
use crate::tbin::{tbin_flush_and_push, tbin_refill, tls_top_slot, try_pop, try_push};

#[link(name = "pthread")]
unsafe extern "C" {}

// === Rust `#[global_allocator]` ===

/// An allocator backed by 2 MiB THP segments and lock-free out-of-band bitmap slabs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sigmalloc;

// SAFETY: `Sigmalloc` is stateless (`Copy`/`Sync`) and upholds all `Allocator` layout, zeroing,
// grow/shrink, and thread-safety contracts.
unsafe impl Allocator for Sigmalloc {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(NonNull::slice_from_raw_parts(layout.dangling_ptr(), 0));
        }
        // SAFETY: `layout.size() > 0`.
        let ptr = unsafe { self.alloc(layout) };
        let nn = NonNull::new(ptr).ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(nn, layout.size()))
    }

    #[inline]
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            return Ok(NonNull::slice_from_raw_parts(layout.dangling_ptr(), 0));
        }
        // SAFETY: `layout.size() > 0`.
        let ptr = unsafe { self.alloc_zeroed(layout) };
        let nn = NonNull::new(ptr).ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(nn, layout.size()))
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if layout.size() != 0 {
            // SAFETY: Caller guarantees `ptr` is live with `layout` and `layout.size() > 0`.
            unsafe {
                self.dealloc(ptr.as_ptr(), layout);
            }
        }
    }

    #[inline]
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        if old_layout.size() == 0 {
            return self.allocate(new_layout);
        }
        if old_layout.align() == new_layout.align() {
            // SAFETY: `ptr` is live with `old_layout` and `new_layout.size() >= old_layout.size() > 0`.
            let np = unsafe { self.realloc(ptr.as_ptr(), old_layout, new_layout.size()) };
            let nn = NonNull::new(np).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(nn, new_layout.size()));
        }
        let next = self.allocate(new_layout)?;
        // SAFETY: `ptr` and `next` are disjoint valid allocations of `>= old_layout.size()` bytes.
        unsafe {
            ptr::copy_nonoverlapping(ptr.as_ptr(), next.as_ptr().cast::<u8>(), old_layout.size());
            self.dealloc(ptr.as_ptr(), old_layout);
        }
        Ok(next)
    }

    #[inline]
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        if old_layout.size() == 0 {
            return self.allocate_zeroed(new_layout);
        }
        // SAFETY: Caller guarantees `ptr` is live with `old_layout` and `new_layout.size() >= old_layout.size()`.
        let next = unsafe { self.grow(ptr, old_layout, new_layout)? };
        let extra = new_layout.size() - old_layout.size();
        if extra > 0 {
            // SAFETY: `next` has `new_layout.size()` writable bytes; zero only the grown tail.
            unsafe {
                ptr::write_bytes(next.as_ptr().cast::<u8>().add(old_layout.size()), 0, extra);
            }
        }
        Ok(next)
    }

    #[inline]
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() <= old_layout.size());
        if new_layout.size() == 0 {
            // SAFETY: Caller guarantees `ptr` is live with `old_layout`.
            unsafe {
                self.deallocate(ptr, old_layout);
            }
            return Ok(NonNull::slice_from_raw_parts(new_layout.dangling_ptr(), 0));
        }
        if old_layout.align() == new_layout.align() {
            // SAFETY: `ptr` is live with `old_layout` and `new_layout.size() > 0`.
            let np = unsafe { self.realloc(ptr.as_ptr(), old_layout, new_layout.size()) };
            let nn = NonNull::new(np).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(nn, new_layout.size()));
        }
        if let Ok(next) = self.allocate(new_layout) {
            // SAFETY: `ptr` and `next` are disjoint valid allocations of `>= new_layout.size()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(
                    ptr.as_ptr(),
                    next.as_ptr().cast::<u8>(),
                    new_layout.size(),
                );
                self.dealloc(ptr.as_ptr(), old_layout);
            }
            return Ok(next);
        }
        // Under OOM, retain `ptr` in place if it already satisfies `new_layout.align()` (`dealloc`
        // recovers the underlying slab/segment class from the pointer address, not `layout`).
        if ptr.as_ptr().addr().is_multiple_of(new_layout.align()) {
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }
        Err(AllocError)
    }
}

// SAFETY: `Sigmalloc` upholds all `GlobalAlloc` alignment, size, zeroing, no-unwind, and
// thread-safety contracts, including preserving `layout.align() > 16` across `realloc`.
unsafe impl GlobalAlloc for Sigmalloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if likely(is_naturally_aligned(layout.size(), layout.align())) {
            return malloc_fast(layout.size());
        }
        if likely(layout.align() <= 256 && layout.size() <= 256) {
            return malloc_fast(round_small_aligned(layout.size(), layout.align()));
        }
        alloc_aligned_impl(layout.align(), layout.size(), None)
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        // Ignore `_layout.size()` and read `slice_class` via `free_fast`: in-place `realloc` shrink
        // slack can leave a smaller logical `Layout` inside a larger size-class slab (or an over-aligned
        // allocation promoted to a larger aligned class), so `class(layout.size())` would corrupt bins.
        // SAFETY: Caller guarantees `ptr` is live and allocated by `Sigmalloc`.
        unsafe {
            free_fast(ptr);
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if likely(is_naturally_aligned(layout.size(), layout.align())) {
            return calloc_impl(1, layout.size());
        }
        let mut zeroed = false;
        let ptr = alloc_aligned_impl(layout.align(), layout.size(), Some(&mut zeroed));
        if !ptr.is_null() && !zeroed && layout.size() > 0 {
            // SAFETY: `ptr` points to at least `layout.size()` writable bytes.
            unsafe {
                ptr::write_bytes(ptr, 0, layout.size());
            }
        }
        ptr
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if likely(is_naturally_aligned(new_size, layout.align())) {
            // Bound every copy by `layout.size().min(new_size)` (not the rounded size-class slot)
            // because `GlobalAlloc` guarantees readability only for `layout.size()` bytes.
            // SAFETY: Caller guarantees `ptr` is live with `layout` and `new_size > 0`.
            return unsafe { realloc_rust(ptr, layout.size(), new_size) };
        }
        // `realloc_rust` guarantees 16-byte alignment for `<= 256 B` and 64-byte alignment for
        // `> 256 B`; requests exceeding that must allocate-copy-free to preserve `layout.align()`.
        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return ptr::null_mut();
        };
        // SAFETY: `new_layout` is validated.
        let np = unsafe { self.alloc(new_layout) };
        if !np.is_null() {
            let copy_n = layout.size().min(new_size);
            if copy_n > 0 {
                // SAFETY: `ptr` and `np` are disjoint valid allocations of `>= copy_n` bytes.
                unsafe {
                    ptr::copy_nonoverlapping(ptr, np, copy_n);
                }
            }
            // SAFETY: `ptr` is live and replaced by `np`.
            unsafe {
                free_fast(ptr);
            }
            return np;
        }
        if new_size <= layout.size() {
            return ptr;
        }
        ptr::null_mut()
    }
}

// === Zero-PLT, zero-stack-frame fast paths ===

#[inline(always)]
pub(crate) extern "C" fn malloc_fast(size: usize) -> *mut u8 {
    let Some(ci) = lut_class(size) else {
        become malloc_slow(size);
    };
    // SAFETY: `lut_class` guarantees `ci < TCACHE_CLASSES`.
    if let Some(ptr) = unsafe { try_pop(ci) } {
        return ptr;
    }
    // SAFETY: `lut_class` guarantees `ci < TCACHE_CLASSES`.
    unsafe { become tbin_refill(ci) }
}

#[inline(always)]
pub(crate) unsafe extern "C" fn free_fast(ptr: *mut u8) {
    if unlikely(ptr.is_null()) {
        return;
    }
    // Unsigned wrap puts addresses below `base_ptr` near `2^49 - 1` after `>> 15` (far above
    // `committed`). Both loads are `Relaxed`: any live arena pointer synchronized-with its
    // allocation (which happened-after the arena commit), and if `base_ptr` is still null any
    // normal `mmap` address wraps above `committed`.
    let committed = ARENA_BOUNDS.committed_slices.load(Ordering::Relaxed);
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    let gslice = ptr.addr().wrapping_sub(base_ptr.addr()) >> SLICE_SHIFT;
    if likely(gslice < committed) {
        // Re-derive from `ARENA_BOUNDS.base` so pointers recycled into `tbin` carry full arena
        // provenance (preventing Stacked Borrows UB when a narrowed Rust pointer is reused).
        let rebased = base_ptr.with_addr(ptr.addr());
        // SAFETY: Caller passes a live arena pointer (synchronizing-with the commit) and `gslice < committed`.
        let ci = usize::from(unsafe {
            (*slice_class_ptr(base_ptr).add(gslice)).load(Ordering::Relaxed)
        });
        // SAFETY: `ci < TCACHE_CLASSES` satisfies `try_push`'s precondition.
        if likely(ci < TCACHE_CLASSES) && unsafe { try_push(ci, rebased) } {
            return;
        }
        // SAFETY: `rebased` is a live arena pointer with `gslice < committed`.
        unsafe {
            become free_in_arena_slow_entry(rebased);
        }
    }
    // SAFETY: `ptr` is a live non-null pointer outside the committed arena.
    unsafe { become free_large(ptr) }
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[inline(always)]
pub(crate) unsafe extern "C" fn realloc_impl(old: *mut u8, size: usize) -> *mut u8 {
    if likely(!old.is_null() && size != 0 && size <= MAX_ALLOC_SIZE) {
        let committed = ARENA_BOUNDS.committed_slices.load(Ordering::Relaxed);
        let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
        let gslice = old.addr().wrapping_sub(base_ptr.addr()) >> SLICE_SHIFT;
        if likely(gslice < committed) {
            // Re-derive once from `base_ptr` so `base_ptr` and `old - base_ptr` die immediately
            // (keeping `<realloc>` frameless) while every retained, copied, or recycled pointer
            // carries full arena provenance.
            let rebased = base_ptr.with_addr(old.addr());
            // SAFETY: Live arena pointer + `gslice < committed` guarantees `slice_class[gslice]` is committed.
            let ci_idx = usize::from(unsafe {
                (*slice_class_ptr(base_ptr).add(gslice)).load(Ordering::Relaxed)
            });
            if likely(ci_idx < TCACHE_CLASSES) {
                // SAFETY: `ci_idx < TCACHE_CLASSES < NUM_CLASSES`.
                let old_cap = unsafe { *CLASS_SIZES.get_unchecked(ci_idx) } as usize;
                if should_retain_on_shrink(old_cap, size) {
                    return rebased;
                }
                let copy_n = old_cap.min(size);
                if likely(copy_n <= 512)
                    && let Some(new_ci) = lut_class(size)
                {
                    // `classes.rs` proves `!should_retain_on_shrink(old_cap, size)` => `new_ci != ci_idx`,
                    // so `new_slot` and `old_slot` are always distinct `tbin` stacks.
                    // SAFETY: `new_ci < TCACHE_CLASSES`, `ci_idx < TCACHE_CLASSES`, `new_ci != ci_idx`;
                    // `new_top` and `old_top` active checks prove `np` pop and `*old_top` push are in bounds
                    // and `np` and `rebased` are disjoint allocations of `>= copy_n` bytes (C callers may use
                    // up to `malloc_usable_size == old_cap`).
                    unsafe {
                        let new_slot = tls_top_slot(new_ci);
                        let new_top = *new_slot;
                        let old_slot = tls_top_slot(ci_idx);
                        let old_top = *old_slot;
                        let next_old_top = old_top.wrapping_add(1);
                        if likely(
                            (new_top.addr() & TBIN_ACTIVE_MASK) != 0
                                && (next_old_top.addr() & TBIN_ACTIVE_MASK) != 0,
                        ) {
                            let next_new_top = new_top.sub(1);
                            *new_slot = next_new_top;
                            let np = *next_new_top;
                            copy_disjoint_512(np, rebased, copy_n);
                            *old_top = rebased;
                            *old_slot = next_old_top;
                            return np;
                        }
                    }
                }
            }
            // SAFETY: Caller guarantees `rebased` is a live arena allocation.
            unsafe { become realloc_slow(rebased, size) }
        }
    }
    // SAFETY: Caller guarantees `old` is null or a live allocation.
    unsafe { become realloc_slow(old, size) }
}

#[inline]
unsafe fn realloc_rust(old: *mut u8, old_size: usize, new_size: usize) -> *mut u8 {
    if likely(!old.is_null() && new_size != 0 && new_size <= MAX_ALLOC_SIZE) {
        let committed = ARENA_BOUNDS.committed_slices.load(Ordering::Relaxed);
        let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
        let gslice = old.addr().wrapping_sub(base_ptr.addr()) >> SLICE_SHIFT;
        if likely(gslice < committed) {
            let rebased = base_ptr.with_addr(old.addr());
            // SAFETY: Live arena pointer + `gslice < committed` guarantees `slice_class[gslice]` is committed.
            let ci_idx = usize::from(unsafe {
                (*slice_class_ptr(base_ptr).add(gslice)).load(Ordering::Relaxed)
            });
            if likely(ci_idx < TCACHE_CLASSES) {
                // SAFETY: `ci_idx < TCACHE_CLASSES < NUM_CLASSES`.
                let old_cap = unsafe { *CLASS_SIZES.get_unchecked(ci_idx) } as usize;
                if should_retain_on_shrink(old_cap, new_size) {
                    return rebased;
                }
                let copy_n = old_cap.min(old_size).min(new_size);
                if likely(copy_n <= 512)
                    && let Some(new_ci) = lut_class(new_size)
                {
                    // SAFETY: Same invariants as `realloc_impl`, with `copy_n <= old_size.min(new_size)`
                    // respecting Rust's `GlobalAlloc` layout readability bound.
                    unsafe {
                        let new_slot = tls_top_slot(new_ci);
                        let new_top = *new_slot;
                        let old_slot = tls_top_slot(ci_idx);
                        let old_top = *old_slot;
                        let next_old_top = old_top.wrapping_add(1);
                        if likely(
                            (new_top.addr() & TBIN_ACTIVE_MASK) != 0
                                && (next_old_top.addr() & TBIN_ACTIVE_MASK) != 0,
                        ) {
                            let next_new_top = new_top.sub(1);
                            *new_slot = next_new_top;
                            let np = *next_new_top;
                            copy_disjoint_512(np, rebased, copy_n);
                            *old_top = rebased;
                            *old_slot = next_old_top;
                            return np;
                        }
                    }
                }
            }
            // SAFETY: Caller guarantees `rebased` is live with at least `old_size` readable bytes.
            return unsafe { realloc_slow_bounded(rebased, new_size, old_size) };
        }
    }
    // SAFETY: Caller guarantees `old` is live with at least `old_size` readable bytes.
    unsafe { realloc_slow_bounded(old, new_size, old_size) }
}

#[inline(always)]
pub(crate) extern "C" fn calloc_impl(nmemb: usize, size: usize) -> *mut u8 {
    if let Some(total) = nmemb.checked_mul(size)
        && let Some(ci) = lut_class(total)
        // SAFETY: `lut_class` guarantees `ci < TCACHE_CLASSES`.
        && let Some(ptr) = unsafe { try_pop(ci) }
    {
        if likely(total > 0) {
            // `tbin` holds recycled dirty blocks; `write_bytes` tail-calls `memset` here,
            // while `calloc_slow` skips zeroing when `alloc_aligned_impl` returns virgin pages.
            // SAFETY: `ptr` points to at least `total` writable bytes.
            unsafe {
                ptr::write_bytes(ptr, 0, total);
            }
        }
        return ptr;
    }
    become calloc_slow(nmemb, size)
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[inline(always)]
pub(crate) unsafe extern "C" fn posix_memalign_impl(
    memptr: *mut *mut c_void,
    alignment: usize,
    size: usize,
) -> c_int {
    // Explicit `8 | 16` folds to `add $-8; test $-9` instead of a general `is_power_of_two` popcnt check.
    if likely(matches!(alignment, 8 | 16))
        && let Some(ci) = lut_class(size)
        // SAFETY: `lut_class` guarantees `ci < TCACHE_CLASSES`.
        && let Some(ptr) = unsafe { try_pop(ci) }
    {
        // SAFETY: Caller provides a valid writable `memptr` slot.
        unsafe {
            *memptr = ptr.cast::<c_void>();
        }
        return 0;
    }
    // SAFETY: Caller upholds the POSIX `posix_memalign` contract.
    unsafe { become posix_memalign_slow(memptr, alignment, size) }
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[inline(always)]
pub(crate) extern "C" fn aligned_alloc_impl(alignment: usize, size: usize) -> *mut u8 {
    if likely(matches!(alignment, 1 | 2 | 4 | 8 | 16) && size <= LUT_MAX_SIZE) {
        return malloc_fast(size);
    }
    if unlikely(alignment == 0 || !alignment.is_power_of_two()) {
        set_errno(libc::EINVAL);
        return ptr::null_mut();
    }
    if likely(is_naturally_aligned(size, alignment)) {
        return malloc_fast(size);
    }
    if likely(alignment <= 256 && size <= 256) {
        return malloc_fast(round_small_aligned(size, alignment));
    }
    become aligned_alloc_slow(alignment, size)
}

// === Secondary C ABI wrappers ===

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[inline]
pub(crate) unsafe fn usable_size_impl(ptr: *mut u8) -> usize {
    if ptr.is_null() {
        return 0;
    }
    let committed = ARENA_BOUNDS.committed_slices.load(Ordering::Relaxed);
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    let gslice = ptr.addr().wrapping_sub(base_ptr.addr()) >> SLICE_SHIFT;
    if likely(gslice < committed) {
        // SAFETY: Live arena pointer + `gslice < committed` guarantees `slice_class` and `all_slabs` are committed.
        unsafe {
            let ci = usize::from((*slice_class_ptr(base_ptr).add(gslice)).load(Ordering::Relaxed));
            // Narrowing on `< NUM_CLASSES` proves the index in-bounds to LLVM, avoiding a
            // `panic_bounds_check` frame and `.gcc_except_table` LSDA under `panic = "unwind"`.
            if likely(ci < NUM_CLASSES) {
                return CLASS_SIZES[ci] as usize;
            }
            // Medium spans (`CLASS_MEDIUM == 0xFF`) always return their head slice directly (`head == gslice`).
            let slab = SlabPtr::new_unchecked(arena_maps().all_slabs.add(gslice));
            return slab.block_size() as usize;
        }
    }
    large_usable_size(ptr)
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[inline]
pub(crate) fn memalign_impl(alignment: usize, size: usize) -> *mut u8 {
    if alignment <= 16 {
        return malloc_fast(size);
    }
    let Some(pow2) = alignment.checked_next_power_of_two() else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };
    aligned_alloc_impl(pow2, size)
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[cold]
#[inline(never)]
pub(crate) fn valloc_impl(size: usize) -> *mut u8 {
    alloc_aligned_impl(page_size(), size, None)
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[cold]
#[inline(never)]
pub(crate) fn pvalloc_impl(size: usize) -> *mut u8 {
    let ps = page_size();
    let Some(mut rounded) = checked_round_up_pow2(size, ps) else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };
    if rounded == 0 {
        rounded = ps;
    }
    alloc_aligned_impl(ps, rounded, None)
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[inline]
pub(crate) unsafe fn reallocarray_impl(ptr: *mut u8, nmemb: usize, size: usize) -> *mut u8 {
    let Some(total) = nmemb.checked_mul(size) else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };
    if unlikely(total > MAX_ALLOC_SIZE) {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    // SAFETY: Caller guarantees `ptr` is null or a live allocation.
    unsafe { realloc_impl(ptr, total) }
}

// === Cold `become` slow-path targets & aligned allocation router ===
//
// Every slow-path callee targeted by `become` shares its caller's exact `extern "C"` parameter
// and return signature so LLVM lowers the fallback to a zero-frame tail `jmp` with no entry spills.

#[cold]
#[inline(never)]
extern "C" fn malloc_slow(size: usize) -> *mut u8 {
    alloc_aligned_impl(16, size, None)
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[cold]
#[inline(never)]
extern "C" fn aligned_alloc_slow(alignment: usize, size: usize) -> *mut u8 {
    alloc_aligned_impl(alignment, size, None)
}

#[cold]
#[inline(never)]
unsafe extern "C" fn free_in_arena_slow_entry(ptr: *mut u8) {
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    let rebased = base_ptr.with_addr(ptr.addr());
    let gslice = ptr.addr().wrapping_sub(base_ptr.addr()) >> SLICE_SHIFT;
    // SAFETY: Caller verified `ptr` is a live arena pointer with `gslice < committed_slices`.
    unsafe {
        let ci = (*slice_class_ptr(base_ptr).add(gslice)).load(Ordering::Relaxed);
        let ci_idx = usize::from(ci);
        if ci_idx < TCACHE_CLASSES {
            tbin_flush_and_push(ci_idx, rebased);
            return;
        }
        free_arena_slow(base_ptr.addr(), gslice as u32, ci, rebased);
    }
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[cold]
#[inline(never)]
unsafe extern "C" fn realloc_slow(old: *mut u8, size: usize) -> *mut u8 {
    // SAFETY: Caller guarantees `old` is null or a live allocation (C callers may use full slot).
    unsafe { realloc_slow_bounded(old, size, usize::MAX) }
}

#[cold]
#[inline(never)]
unsafe fn realloc_slow_bounded(old: *mut u8, size: usize, copy_cap: usize) -> *mut u8 {
    if old.is_null() {
        return malloc_fast(size);
    }
    if size == 0 {
        // SAFETY: `old` is a live allocation.
        unsafe {
            free_fast(old);
        }
        return ptr::null_mut();
    }
    if size > MAX_ALLOC_SIZE {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }

    let committed = ARENA_BOUNDS.committed_slices.load(Ordering::Relaxed);
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    let gslice = old.addr().wrapping_sub(base_ptr.addr()) >> SLICE_SHIFT;
    if gslice < committed {
        let rebased = base_ptr.with_addr(old.addr());
        // SAFETY: Live arena pointer + `gslice < committed` guarantees `slice_class[gslice]` is committed.
        let ci = unsafe { (*slice_class_ptr(base_ptr).add(gslice)).load(Ordering::Relaxed) };
        let ci_idx = usize::from(ci);
        if ci_idx < TCACHE_CLASSES {
            let old_cap = CLASS_SIZES[ci_idx] as usize;
            if should_retain_on_shrink(old_cap, size) {
                return rebased;
            }
            let np = malloc_fast(size);
            if np.is_null() {
                // Under OOM, a shrinking `realloc` retains the valid old block rather than returning null.
                return if size <= old_cap { rebased } else { ptr::null_mut() };
            }
            let copy_n = old_cap.min(copy_cap).min(size);
            // SAFETY: `np` and `rebased` are disjoint live allocations with `>= copy_n` readable/writable bytes.
            unsafe {
                ptr::copy_nonoverlapping(rebased, np, copy_n);
                free_fast(rebased);
            }
            return np;
        }
        // SAFETY: `rebased` is a live arena allocation at `gslice` with at least `copy_cap.min(old_cap)` readable bytes.
        return unsafe {
            realloc_medium_or_large(
                rebased,
                size,
                copy_cap,
                ReallocSource::Arena { base_ptr, gslice, class_tag: ci },
            )
        };
    }
    // SAFETY: `old` is a live large allocation.
    unsafe { realloc_medium_or_large(old, size, copy_cap, ReallocSource::Large) }
}

#[cold]
#[inline(never)]
extern "C" fn calloc_slow(nmemb: usize, size: usize) -> *mut u8 {
    let Some(total) = nmemb.checked_mul(size) else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };
    if total > MAX_ALLOC_SIZE {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    let mut zeroed = false;
    let ptr = alloc_aligned_impl(16, total, Some(&mut zeroed));
    if !ptr.is_null() && !zeroed && total > 0 {
        // SAFETY: `ptr` points to at least `total` writable bytes.
        unsafe {
            ptr::write_bytes(ptr, 0, total);
        }
    }
    ptr
}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[cold]
#[inline(never)]
unsafe extern "C" fn posix_memalign_slow(
    memptr: *mut *mut c_void,
    alignment: usize,
    size: usize,
) -> c_int {
    if unlikely(alignment < size_of::<*mut c_void>() || !alignment.is_power_of_two()) {
        return libc::EINVAL;
    }
    let ptr = {
        let _guard = ErrnoGuard::new();
        if matches!(alignment, 8 | 16)
            && let Some(ci) = lut_class(size)
        {
            // SAFETY: `lut_class` guarantees `ci < TCACHE_CLASSES`.
            unsafe { tbin_refill(ci) }
        } else if is_naturally_aligned(size, alignment) {
            malloc_fast(size)
        } else if alignment <= 256 && size <= 256 {
            malloc_fast(round_small_aligned(size, alignment))
        } else {
            alloc_aligned_impl(alignment, size, None)
        }
    };
    if ptr.is_null() {
        return libc::ENOMEM;
    }
    // SAFETY: Caller provides valid writable `memptr`.
    unsafe {
        *memptr = ptr.cast::<c_void>();
    }
    0
}

#[inline(always)]
fn alloc_class_fast(ci: usize, out_zeroed: Option<&mut bool>) -> *mut u8 {
    if ci < TCACHE_CLASSES {
        if let Some(flag) = out_zeroed {
            *flag = false;
        }
        // SAFETY: `ci < TCACHE_CLASSES`.
        if let Some(ptr) = unsafe { try_pop(ci) } {
            return ptr;
        }
        // SAFETY: `ci < TCACHE_CLASSES`.
        return unsafe { tbin_refill(ci) };
    }
    alloc_slab_direct(ci, out_zeroed)
}

#[cold]
#[inline(never)]
fn alloc_aligned_impl(align: usize, size: usize, out_zeroed: Option<&mut bool>) -> *mut u8 {
    if size > MAX_ALLOC_SIZE {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    if align <= 16 {
        // Route sparse `calloc`/`alloc_zeroed` tables above `max_zeroed_slab_bytes()` directly to
        // virgin-preferred 4 KiB `Med4K` slices so untouched pages avoid 2 MiB THP bloat.
        if likely(size <= MAX_SLAB_CLASS_BYTES)
            && !(out_zeroed.is_some() && size > max_zeroed_slab_bytes())
            && let Some(ci) = class_for_size_small(size)
        {
            return alloc_class_fast(ci, out_zeroed);
        }
        if size <= MEDIUM_MAX_BYTES {
            return alloc_medium(size, out_zeroed);
        }
        return alloc_large(size, SEG_SIZE, out_zeroed);
    }

    // Every slab base `arena_base + (gslice << 15)` is 32 KiB (`SLICE_SIZE`) aligned, so any
    // power-of-two `align <= 32 KiB` is satisfied by a class whose block size is a multiple of `align`.
    if align <= SLICE_SIZE {
        let req = size.max(align);
        if req <= MAX_SLAB_CLASS_BYTES
            && !(out_zeroed.is_some() && req > max_zeroed_slab_bytes())
            && let Some(mut ci) = class_for_size_small(req)
        {
            while ci < NUM_CLASSES && (CLASS_SIZES[ci] as usize & (align - 1)) != 0 {
                ci += 1;
            }
            if ci < NUM_CLASSES {
                return alloc_class_fast(ci, out_zeroed);
            }
        }
        if req <= MEDIUM_MAX_BYTES {
            return alloc_medium(req, out_zeroed);
        }
    }

    if align == SEG_SIZE && size <= SEG_SIZE {
        return alloc_medium(SEG_SIZE, out_zeroed);
    }

    alloc_large(size, align.max(SEG_SIZE), out_zeroed)
}

#[inline(always)]
unsafe fn copy_disjoint_512(dst: *mut u8, src: *const u8, len: usize) {
    // SAFETY: Caller guarantees `dst` and `src` are disjoint valid allocations of `>= len` bytes
    // and `len <= 512`; straight-line overlapping fixed-size chunks avoid loops and calls so
    // `realloc` stays a frameless leaf function with zero callee-saved register spills.
    unsafe {
        if len <= 64 {
            if len >= 32 {
                ptr::copy_nonoverlapping(src, dst, 32);
                ptr::copy_nonoverlapping(src.add(len - 32), dst.add(len - 32), 32);
            } else if len >= 16 {
                ptr::copy_nonoverlapping(src, dst, 16);
                ptr::copy_nonoverlapping(src.add(len - 16), dst.add(len - 16), 16);
            } else if len >= 8 {
                ptr::copy_nonoverlapping(src, dst, 8);
                ptr::copy_nonoverlapping(src.add(len - 8), dst.add(len - 8), 8);
            } else if len >= 4 {
                ptr::copy_nonoverlapping(src, dst, 4);
                ptr::copy_nonoverlapping(src.add(len - 4), dst.add(len - 4), 4);
            } else if len > 0 {
                ptr::copy_nonoverlapping(src, dst, 1);
                ptr::copy_nonoverlapping(src.add(len >> 1), dst.add(len >> 1), 1);
                ptr::copy_nonoverlapping(src.add(len - 1), dst.add(len - 1), 1);
            }
        } else if len <= 128 {
            ptr::copy_nonoverlapping(src, dst, 64);
            ptr::copy_nonoverlapping(src.add(len - 64), dst.add(len - 64), 64);
        } else if len <= 256 {
            // Keep each chunk at 64 B (below x86-64's inline `memcpy` threshold) so LLVM emits
            // pure SSE2 `movups` with zero `call memcpy` and zero callee-saved register spills.
            ptr::copy_nonoverlapping(src, dst, 64);
            ptr::copy_nonoverlapping(src.add(64), dst.add(64), 64);
            ptr::copy_nonoverlapping(src.add(len - 128), dst.add(len - 128), 64);
            ptr::copy_nonoverlapping(src.add(len - 64), dst.add(len - 64), 64);
        } else {
            ptr::copy_nonoverlapping(src, dst, 64);
            ptr::copy_nonoverlapping(src.add(64), dst.add(64), 64);
            ptr::copy_nonoverlapping(src.add(128), dst.add(128), 64);
            ptr::copy_nonoverlapping(src.add(192), dst.add(192), 64);
            ptr::copy_nonoverlapping(src.add(len - 256), dst.add(len - 256), 64);
            ptr::copy_nonoverlapping(src.add(len - 192), dst.add(len - 192), 64);
            ptr::copy_nonoverlapping(src.add(len - 128), dst.add(len - 128), 64);
            ptr::copy_nonoverlapping(src.add(len - 64), dst.add(len - 64), 64);
        }
    }
}
