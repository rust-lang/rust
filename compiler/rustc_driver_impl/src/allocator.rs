/// This macro overrides the C allocator (i.e., `malloc`) in final binaries by linking
/// jemalloc with the override feature enabled. The C allocator is used by the default
/// Rust allocator (`alloc::System`) on Unix targets but not on Windows targets.
#[cfg(feature = "jemalloc")]
#[macro_export]
macro_rules! override_c_allocator_in_binary {
    () => {
        // NOTE: even though Cargo passes `--extern` for this in rustc-main, the crate still has
        // to be named for the compiler to see the `#[used]` inside it, see
        // <https://github.com/rust-lang/rust/issues/64402>.
        //
        // FIXME(madsmtm): for the rustc-private tools this is loaded from the sysroot that was
        // built with the other `rustc` crates, instead of via Cargo as you'd normally do. This is
        // currently needed for LTO due to <https://github.com/rust-lang/cc-rs/issues/1613>.
        extern crate tikv_jemalloc_sys as _;
    };
}

/// This macro does nothing when no allocator features are enabled.
#[cfg(not(feature = "jemalloc"))]
#[macro_export]
macro_rules! override_c_allocator_in_binary {
    () => {};
}

// njn: weirdly enough, alloc+copy+free is faster than realloc in jemalloc when the allocations are
// small
struct NoSmallReallocsAlloc;

unsafe impl std::alloc::GlobalAlloc for NoSmallReallocsAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe { std::alloc::GlobalAlloc::alloc(&std::alloc::System, layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::GlobalAlloc::dealloc(&std::alloc::System, ptr, layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        unsafe { std::alloc::GlobalAlloc::alloc_zeroed(&std::alloc::System, layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        // njn: explain: grow small blocks with allocate + copy + free
        // instead of `realloc`. Set `SMALL_GROW_MAX` to 0 to get the baseline build.
        const SMALL_GROW_MAX: usize = 14336;

        if new_size > layout.size() && layout.size() <= SMALL_GROW_MAX {
            unsafe {
                let new_layout =
                    std::alloc::Layout::from_size_align_unchecked(new_size, layout.align());
                let new_ptr = std::alloc::GlobalAlloc::alloc(&std::alloc::System, new_layout);
                if !new_ptr.is_null() {
                    std::ptr::copy_nonoverlapping(ptr, new_ptr, layout.size());
                    std::alloc::GlobalAlloc::dealloc(&std::alloc::System, ptr, layout);
                }
                new_ptr
            }
        } else {
            unsafe { std::alloc::GlobalAlloc::realloc(&std::alloc::System, ptr, layout, new_size) }
        }
    }
}

#[global_allocator]
static GLOBAL: NoSmallReallocsAlloc = NoSmallReallocsAlloc;
