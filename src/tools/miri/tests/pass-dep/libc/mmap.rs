//@ignore-target: windows # No mmap on Windows
//@compile-flags: -Zmiri-disable-isolation -Zmiri-permissive-provenance
//@run-native

#[path = "../../utils/libc.rs"]
#[macro_use]
mod libc_utils;

use std::{ptr, slice};

use libc_utils::{errno_check, errno_result};

fn test_mmap<Offset: Default>(
    mmap: unsafe extern "C" fn(
        *mut libc::c_void,
        libc::size_t,
        libc::c_int,
        libc::c_int,
        libc::c_int,
        Offset,
    ) -> *mut libc::c_void,
) {
    let page_size = page_size::get();
    let ptr = unsafe {
        mmap(
            ptr::null_mut(),
            page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            Default::default(),
        )
    };
    assert!(!ptr.is_null());

    // Ensure that freshly mapped allocations are zeroed
    let slice = unsafe { slice::from_raw_parts_mut(ptr as *mut u8, page_size) };
    let zeros = vec![0u8; page_size];
    assert_eq!(slice, &zeros);

    // Do some writes, make sure they worked
    unsafe { slice.as_mut_ptr().write_bytes(1u8, slice.len()) };
    assert_eq!(slice[0], 1);
    assert_eq!(slice[page_size - 1], 1);

    // Ensure that we can munmap
    errno_check(unsafe { libc::munmap(ptr, page_size) });

    // Test all of our error conditions
    let ptr = unsafe {
        mmap(
            ptr::null_mut(),
            page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_SHARED | libc::MAP_ANONYMOUS, // Can't be both private and shared
            0,
            Default::default(),
        )
    };
    // Native macOS seems to succeed here, though POSIX says one cannot have both flags.
    if cfg!(all(not(miri), target_vendor = "apple")) {
        // Confirm buggy behavior.
        assert_ne!(ptr, libc::MAP_FAILED);
    } else {
        assert_eq!(ptr, libc::MAP_FAILED);
        assert_eq!(libc_utils::errno(), libc::EINVAL);
    }

    let ptr = unsafe {
        mmap(
            ptr::null_mut(),
            0, // Can't map no memory
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            Default::default(),
        )
    };
    assert_eq!(ptr, libc::MAP_FAILED);
    assert_eq!(libc_utils::errno(), libc::EINVAL);

    // We can map half a page (it gets rounded up).
    let ptr = unsafe {
        mmap(
            ptr::null_mut(),
            page_size / 2,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            Default::default(),
        )
    };
    assert!(!ptr.is_null());
    errno_check(unsafe { libc::munmap(ptr, page_size) });

    // We report an error for mappings whose length cannot be rounded up to a multiple of
    // the page size.
    let ptr = unsafe {
        mmap(
            ptr::null_mut(),
            usize::MAX - 1,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            Default::default(),
        )
    };
    assert_eq!(ptr, libc::MAP_FAILED);
    // Linux: ENOMEM, macOS: EINVAL
    std::assert_matches!(libc_utils::errno(), libc::ENOMEM | libc::EINVAL);

    // We report an error when trying to munmap an address which is not a multiple of the page size
    let err = errno_result(unsafe { libc::munmap(ptr::without_provenance_mut(1), page_size) })
        .unwrap_err();
    assert_os_err!(err, libc::EINVAL);
}

fn test_mprotect() {
    let page_size = page_size::get();
    let ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            4 * page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            Default::default(),
        )
    };
    assert!(!ptr.is_null());

    // Protect part of it redundantly.
    errno_check(unsafe {
        libc::mprotect(
            ptr.byte_add(2 * page_size),
            /* size */ 42,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    });

    // Protect everything redundantly.
    errno_check(unsafe { libc::mprotect(ptr, 4 * page_size, libc::PROT_READ | libc::PROT_WRITE) });

    // Protect with size 0 works for dangling pointers (but does not do anything).
    errno_check(unsafe {
        libc::mprotect(ptr.wrapping_byte_add(32 * page_size), 0, libc::PROT_READ | libc::PROT_WRITE)
    });
    errno_check(unsafe { libc::mprotect(ptr::null_mut(), 0, libc::PROT_READ | libc::PROT_WRITE) });

    // We report an error when the address is not a multiple of the page size.
    // (Except that native FreeBSD seems to strangely allow this.)
    if cfg!(miri) || !cfg!(target_os = "freebsd") {
        let err = errno_result(unsafe {
            libc::mprotect(ptr.byte_add(11), page_size, libc::PROT_READ | libc::PROT_WRITE)
        })
        .unwrap_err();
        assert_os_err!(err, libc::EINVAL);
    }
}

fn test_madvise() {
    let page_size = page_size::get();
    let ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            4 * page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            Default::default(),
        )
    };
    assert!(!ptr.is_null());

    for advice in [libc::MADV_NORMAL, libc::MADV_RANDOM, libc::MADV_SEQUENTIAL, libc::MADV_WILLNEED]
    {
        // Advise part of it redundantly.
        errno_check(unsafe { libc::madvise(ptr.byte_add(2 * page_size), 42, advice) });

        // Protect everything redundantly.
        errno_check(unsafe { libc::madvise(ptr, 4 * page_size, advice) });
    }

    // We report an error when the address is not a multiple of the page size.
    // (Except that native FreeBSD and macOS seem to allow this.)
    if cfg!(miri) || !cfg!(any(target_vendor = "apple", target_os = "freebsd")) {
        let err =
            errno_result(unsafe { libc::madvise(ptr.byte_add(11), page_size, libc::MADV_NORMAL) })
                .unwrap_err();
        assert_os_err!(err, libc::EINVAL);
    }

    // We report an error if the length cannot be rounded up to a multiple of the page size.
    let err =
        errno_result(unsafe { libc::madvise(ptr, usize::MAX - 1, libc::MADV_NORMAL) }).unwrap_err();
    // Report ENOMEM on 32bit Linux (but EINVAL on 64bit)?!
    assert_os_err!(err, libc::EINVAL | libc::ENOMEM);
}

#[cfg(target_os = "linux")]
fn test_mremap() {
    let page_size = page_size::get();
    let ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            page_size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    unsafe { ptr.write_bytes(1u8, page_size) };

    let ptr = unsafe { libc::mremap(ptr, page_size, page_size * 2, libc::MREMAP_MAYMOVE) };
    assert!(!ptr.is_null());

    let slice = unsafe { slice::from_raw_parts_mut(ptr as *mut u8, page_size * 2) };
    // Old data is preserved
    assert_eq!(slice[0], 1);
    assert_eq!(slice[page_size - 1], 1);
    // New data is 0.
    assert_eq!(slice[page_size], 0);
    assert_eq!(slice[page_size * 2 - 1], 0);

    errno_check(unsafe { libc::munmap(ptr, page_size * 2) });

    // Test all of our error conditions
    // Not aligned
    let ptr = unsafe {
        libc::mremap(ptr::without_provenance_mut(1), page_size, page_size, libc::MREMAP_MAYMOVE)
    };
    assert_eq!(ptr, libc::MAP_FAILED);
    assert_eq!(libc_utils::errno(), libc::EINVAL);

    // Zero size
    let ptr = unsafe { libc::mremap(ptr::null_mut(), page_size, 0, libc::MREMAP_MAYMOVE) };
    assert_eq!(ptr, libc::MAP_FAILED);
    assert_eq!(libc_utils::errno(), libc::EINVAL);

    // Not setting MREMAP_MAYMOVE
    let ptr = unsafe { libc::mremap(ptr::null_mut(), page_size, page_size, 0) };
    assert_eq!(ptr, libc::MAP_FAILED);
    assert_eq!(libc_utils::errno(), libc::EFAULT);
}

fn main() {
    test_mmap(libc::mmap);
    #[cfg(target_os = "linux")]
    test_mmap(libc::mmap64);
    test_mprotect();
    test_madvise();
    #[cfg(target_os = "linux")]
    test_mremap();
}
