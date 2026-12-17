//@ignore-target: windows # Supported only on unixes
//@run-native

fn main() {
    unsafe {
        let mut buf = vec![0u8; 64];
        assert_eq!(libc::strerror_r(libc::EPERM, buf.as_mut_ptr().cast(), buf.len()), 0);
        assert_eq!(libc::strerror_r(0, buf.as_mut_ptr().cast(), buf.len()), 0);
        // Invalid error number
        assert_eq!(libc::strerror_r(-1i32, buf.as_mut_ptr().cast(), buf.len()), libc::EINVAL);
        // This buffer is deliberately too small so this triggers ERANGE.
        let mut buf_small = vec![0u8; 2];
        assert_eq!(
            libc::strerror_r(libc::E2BIG, buf_small.as_mut_ptr().cast(), buf_small.len()),
            libc::ERANGE
        );
    }
}
