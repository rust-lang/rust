//! Isolated-process regression test for `malloc_trim(0)` purge return semantics.
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    feature = "c-api",
    not(feature = "test-prefix")
))]

use std::ptr;

#[global_allocator]
static ALLOC: sigmalloc::Sigmalloc = sigmalloc::Sigmalloc;

#[test]
fn malloc_trim_purges_cached_empty_segments_and_reports_idempotently() {
    let mut ptrs = Vec::with_capacity(8);
    for _ in 0..8 {
        // SAFETY: Valid `calloc` request for 512 KiB.
        unsafe {
            let p = sigmalloc::calloc(1, 512 * 1024);
            assert!(!p.is_null());
            ptr::write_bytes(p.cast::<u8>(), 0xBB, 512 * 1024);
            ptrs.push(p);
        }
    }
    for p in ptrs {
        // SAFETY: `p` is a live allocation from `calloc`.
        unsafe {
            sigmalloc::free(p);
        }
    }

    // SAFETY: No other tests share this process; first `malloc_trim(0)` purges the cached empty
    // segments (`1`), and an immediate second call observes none left (`0`).
    unsafe {
        assert_eq!(sigmalloc::malloc_trim(0), 1);
        assert_eq!(sigmalloc::malloc_trim(0), 0);
    }
}
