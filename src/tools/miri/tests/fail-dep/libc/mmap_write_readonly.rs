//@compile-flags: -Zmiri-disable-isolation
//@ignore-target: windows # No mmap on Windows

/// Create a read-only allocation via mmap, then write to it.
fn main() {
    unsafe {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_READ,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
        .cast::<u8>();
        *ptr = 42; //~ ERROR: is read-only
    }
}
