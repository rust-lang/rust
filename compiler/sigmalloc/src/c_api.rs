//! Public 16-symbol C / glibc / LLVM dynamic allocator ABI exports and `--gc-sections` anchor.

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use core::ffi::{c_int, c_void};

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
use crate::imp::{
    aligned_alloc_impl, calloc_impl, free_fast, malloc_fast, memalign_impl, posix_memalign_impl,
    pvalloc_impl, realloc_impl, reallocarray_impl, usable_size_impl, valloc_impl,
};

/// An opaque code-pointer wrapper used to retain C ABI entry points against `--gc-sections`.
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct FnAnchor(*const ());

// SAFETY: Function entry-point addresses are immutable global code pointers.
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
unsafe impl Sync for FnAnchor {}

#[cfg(any(feature = "c-api", feature = "test-prefix"))]
macro_rules! define_c_exports {
    (
        $malloc:ident,
        $free:ident,
        $calloc:ident,
        $realloc:ident,
        $posix_memalign:ident,
        $aligned_alloc:ident,
        $memalign:ident,
        $valloc:ident,
        $pvalloc:ident,
        $reallocarray:ident,
        $malloc_usable_size:ident,
        $cfree:ident,
        $free_sized:ident,
        $free_aligned_sized:ident,
        $mallopt:ident,
        $malloc_trim:ident
    ) => {
        /// Allocates `size` bytes of 16-byte-aligned uninitialized heap memory.
        ///
        /// # Safety
        ///
        /// Follows the C `malloc` ABI; callers must check for a null return value before dereferencing.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $malloc(size: usize) -> *mut c_void {
            malloc_fast(size).cast::<c_void>()
        }

        /// Releases a block previously allocated by this allocator, or does nothing if `ptr` is null.
        ///
        /// # Safety
        ///
        /// `ptr` must be null or a live pointer returned by this allocator that has not yet been freed.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $free(ptr: *mut c_void) {
            // SAFETY: Caller upholds the C `free` contract.
            unsafe {
                free_fast(ptr.cast::<u8>());
            }
        }

        /// Allocates zero-initialized memory for an array of `nmemb` elements of `size` bytes each.
        ///
        /// # Safety
        ///
        /// Follows the C `calloc` ABI; callers must check for a null return value before dereferencing.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $calloc(nmemb: usize, size: usize) -> *mut c_void {
            calloc_impl(nmemb, size).cast::<c_void>()
        }

        /// Resizes the allocation at `old` to `size` bytes, preserving up to `min(old_size, size)` bytes.
        ///
        /// # Safety
        ///
        /// `old` must be null or a live pointer previously returned by this allocator.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $realloc(old: *mut c_void, size: usize) -> *mut c_void {
            // SAFETY: Caller upholds the C `realloc` contract.
            unsafe { realloc_impl(old.cast::<u8>(), size).cast::<c_void>() }
        }

        /// Allocates `size` bytes aligned to `alignment` and writes the address to `*memptr`.
        ///
        /// # Safety
        ///
        /// `memptr` must point to a valid writable `*mut c_void` slot when `alignment` is valid.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $posix_memalign(
            memptr: *mut *mut c_void,
            alignment: usize,
            size: usize,
        ) -> c_int {
            // SAFETY: Caller upholds the POSIX `posix_memalign` contract.
            unsafe { posix_memalign_impl(memptr, alignment, size) }
        }

        /// Allocates `size` bytes aligned to power-of-two `alignment`, returning null on invalid alignment or OOM.
        ///
        /// # Safety
        ///
        /// Follows the C11 `aligned_alloc` ABI; callers must check for a null return value before dereferencing.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $aligned_alloc(alignment: usize, size: usize) -> *mut c_void {
            aligned_alloc_impl(alignment, size).cast::<c_void>()
        }

        /// Allocates `size` bytes aligned to `alignment` (rounding non-power-of-two alignments up per glibc `memalign`).
        ///
        /// # Safety
        ///
        /// Follows the POSIX/glibc `memalign` ABI; callers must check for a null return value.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $memalign(alignment: usize, size: usize) -> *mut c_void {
            memalign_impl(alignment, size).cast::<c_void>()
        }

        /// Allocates `size` bytes aligned to the OS page size.
        ///
        /// # Safety
        ///
        /// Follows the legacy `valloc` ABI; callers must check for a null return value.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $valloc(size: usize) -> *mut c_void {
            valloc_impl(size).cast::<c_void>()
        }

        /// Allocates `size` bytes rounded up to and aligned to the OS page size.
        ///
        /// # Safety
        ///
        /// Follows the glibc `pvalloc` ABI; callers must check for a null return value.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $pvalloc(size: usize) -> *mut c_void {
            pvalloc_impl(size).cast::<c_void>()
        }

        /// Resizes `ptr` to `nmemb * size` bytes, failing with `ENOMEM` on multiplication overflow.
        ///
        /// # Safety
        ///
        /// `ptr` must be null or a live pointer previously returned by this allocator.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $reallocarray(
            ptr: *mut c_void,
            nmemb: usize,
            size: usize,
        ) -> *mut c_void {
            // SAFETY: Caller upholds the `reallocarray` contract.
            unsafe { reallocarray_impl(ptr.cast::<u8>(), nmemb, size).cast::<c_void>() }
        }

        /// Returns the usable byte capacity of the live allocation `ptr`, or `0` when `ptr` is null.
        ///
        /// # Safety
        ///
        /// `ptr` must be null or a live pointer previously returned by this allocator.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $malloc_usable_size(ptr: *mut c_void) -> usize {
            // SAFETY: Caller upholds the `malloc_usable_size` contract.
            unsafe { usable_size_impl(ptr.cast::<u8>()) }
        }

        /// Legacy alias for `free(ptr)`.
        ///
        /// # Safety
        ///
        /// `ptr` must be null or a live pointer previously returned by this allocator.
        #[rustc_align(64)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $cfree(ptr: *mut c_void) {
            // SAFETY: Caller upholds the C `free` contract.
            unsafe {
                free_fast(ptr.cast::<u8>());
            }
        }

        /// C23 sized deallocation entry point.
        ///
        /// # Safety
        ///
        /// `ptr` must be null or a live pointer previously returned by this allocator.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $free_sized(ptr: *mut c_void, _size: usize) {
            // Must look up `slice_class` rather than trusting `_size` because `realloc` shrink slack
            // keeps shrunk allocations inside their original larger slab class.
            // SAFETY: Caller upholds the C23 `free_sized` contract.
            unsafe {
                free_fast(ptr.cast::<u8>());
            }
        }

        /// C23 aligned sized deallocation entry point.
        ///
        /// # Safety
        ///
        /// `ptr` must be null or a live pointer previously returned by this allocator.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $free_aligned_sized(
            ptr: *mut c_void,
            _align: usize,
            _size: usize,
        ) {
            // SAFETY: Caller upholds the C23 `free_aligned_sized` contract.
            unsafe {
                free_fast(ptr.cast::<u8>());
            }
        }

        /// Compatibility stub for glibc `mallopt`; returns `0` to report unrecognized parameters honestly.
        ///
        /// # Safety
        ///
        /// Follows the glibc `mallopt` ABI.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $mallopt(_param: c_int, _value: c_int) -> c_int {
            0
        }

        /// Returns cached empty arena segments to the OS via `MADV_DONTNEED`.
        ///
        /// Returns `1` if at least one 2 MiB segment was purged, or `0` otherwise.
        ///
        /// # Safety
        ///
        /// Follows the glibc `malloc_trim` ABI.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $malloc_trim(_pad: usize) -> c_int {
            c_int::from(crate::segment::seg_trim_empty())
        }

        /// Static anchor table keeping all 16 C allocator symbols live under `--gc-sections`.
        #[used]
        pub static SIGMALLOC_C_ANCHOR: [FnAnchor; 16] = [
            FnAnchor($malloc as *const ()),
            FnAnchor($free as *const ()),
            FnAnchor($calloc as *const ()),
            FnAnchor($realloc as *const ()),
            FnAnchor($posix_memalign as *const ()),
            FnAnchor($aligned_alloc as *const ()),
            FnAnchor($memalign as *const ()),
            FnAnchor($valloc as *const ()),
            FnAnchor($pvalloc as *const ()),
            FnAnchor($reallocarray as *const ()),
            FnAnchor($malloc_usable_size as *const ()),
            FnAnchor($cfree as *const ()),
            FnAnchor($free_sized as *const ()),
            FnAnchor($free_aligned_sized as *const ()),
            FnAnchor($mallopt as *const ()),
            FnAnchor($malloc_trim as *const ()),
        ];
    };
}

#[cfg(all(feature = "c-api", not(feature = "test-prefix")))]
define_c_exports!(
    malloc,
    free,
    calloc,
    realloc,
    posix_memalign,
    aligned_alloc,
    memalign,
    valloc,
    pvalloc,
    reallocarray,
    malloc_usable_size,
    cfree,
    free_sized,
    free_aligned_sized,
    mallopt,
    malloc_trim
);

#[cfg(feature = "test-prefix")]
define_c_exports!(
    sk_malloc,
    sk_free,
    sk_calloc,
    sk_realloc,
    sk_posix_memalign,
    sk_aligned_alloc,
    sk_memalign,
    sk_valloc,
    sk_pvalloc,
    sk_reallocarray,
    sk_malloc_usable_size,
    sk_cfree,
    sk_free_sized,
    sk_free_aligned_sized,
    sk_mallopt,
    sk_malloc_trim
);

#[cfg(feature = "cdylib-panic")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    // SAFETY: Immediate process abort on panic in standalone `#![no_std]` `cdylib`/`staticlib`.
    unsafe { libc::abort() }
}
