//@ignore-target: windows # No libc
//@run-native

#[path = "../../utils/libc.rs"]
mod libc_utils;

use std::ffi::CStr;

use libc_utils::*;

fn main() {
    test_ok();
    // Null ptr SEGFAULTS on FreeBSD, so we make it UB in Miri.
}

fn test_ok() {
    // SAFETY: all zeros for `utsname` is valid.
    let mut uname: libc::utsname = unsafe { std::mem::zeroed() };
    errno_check(unsafe { libc::uname(&mut uname) });

    if cfg!(miri) {
        assert_eq!(unsafe { CStr::from_ptr(&uname.sysname as *const _) }, c"Miri");
        assert_eq!(unsafe { CStr::from_ptr(&uname.nodename as *const _) }, c"Miri");
        assert_eq!(
            unsafe { CStr::from_ptr(&uname.release as *const _) }.to_str().unwrap(),
            env!("CARGO_PKG_VERSION")
        );
        assert_eq!(unsafe { CStr::from_ptr(&uname.version as *const _) }, c"Miri 0.1.0");
        assert_eq!(
            unsafe { CStr::from_ptr(&uname.machine as *const _) }.to_str().unwrap(),
            std::env::consts::ARCH
        );
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert_eq!(unsafe { CStr::from_ptr(&uname.domainname as *const _) }, c"(none)");
    }
}
