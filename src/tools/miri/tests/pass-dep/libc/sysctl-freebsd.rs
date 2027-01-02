//@only-target: freebsd
//@compile-flags: -Zmiri-disable-isolation

use std::ptr;

#[path = "../../utils/libc.rs"]
#[macro_use]
mod libc_utils;
use libc_utils::errno_check;

fn main() {
    let mib =
        [libc::CTL_KERN as i32, libc::KERN_PROC as i32, libc::KERN_PROC_PATHNAME as i32, -1 as i32];
    let mut path_len: usize = 0;
    errno_check(unsafe {
        libc::sysctl(
            mib.as_ptr(),
            mib.len() as libc::c_uint,
            ptr::null_mut(),
            &mut path_len,
            ptr::null(),
            0,
        )
    });
    let mut buf = vec![0u8; path_len];
    errno_check(unsafe {
        libc::sysctl(
            mib.as_ptr(),
            mib.len() as libc::c_uint,
            buf.as_mut_ptr() as *mut libc::c_void,
            &mut path_len,
            ptr::null(),
            0,
        )
    });
    let str = str::from_utf8(&buf).unwrap();
    if cfg!(miri) {
        assert!(str.ends_with("sysctl-freebsd.rs\0"), "unexpected KERN_PROC_PATHNAME: {str:?}");
    } else {
        assert!(str.ends_with("sysctl-freebsd\0"));
    }

    // Test what happens when the buffer is too short:
    // the path just gets chopped off, no trailing 0 is added.
    path_len -= 2;
    let mut buf = vec![0u8; path_len];
    errno_check_err!(
        unsafe {
            libc::sysctl(
                mib.as_ptr(),
                mib.len() as libc::c_uint,
                buf.as_mut_ptr() as *mut libc::c_void,
                &mut path_len,
                ptr::null(),
                0,
            )
        },
        libc::ENOMEM
    );
    let str = str::from_utf8(&buf).unwrap();
    if cfg!(miri) {
        assert!(str.ends_with("sysctl-freebsd.r"), "unexpected KERN_PROC_PATHNAME: {str:?}");
    } else {
        assert!(str.ends_with("sysctl-freebs"));
    }
    // `path_len` is not touched by this.
    assert_eq!(path_len, buf.len());
}
