//@ignore-target: windows android # No posix_spawnp
//@ignore-target: solaris # `std::process::Command::spawn` implemented without `posix_spawnp`, might have a reason
//@compile-flags: -Zmiri-disable-isolation

use std::ptr;
use std::thread::sleep;
use std::time::Duration;

#[path = "../../../utils/libc.rs"]
mod libc_utils;
use libc_utils::*;

fn main() {
    // Create some non-CLOEXEC FDs.
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });
    // Close a standard FD.
    errno_check(unsafe { libc::close(0) });

    let mut child_pid: libc::pid_t = 0;
    let path = c"echo";
    let a1 = c"test_inherit_warnings";
    let argv: [*mut libc::c_char; 3] =
        [path.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];

    unsafe {
        let ret = libc::posix_spawnp(
            /* pid */ &mut child_pid,
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, 0);
    }
    assert!(child_pid > 0);
    // FIXME: No support for waiting for a process,
    // so instead sleep to give the process time to finish.
    sleep(Duration::from_millis(100));
}
