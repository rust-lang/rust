//@compile-flags: -Zmiri-disable-isolation
//@ignore-target: windows android # No posix_spawnp
//@ignore-target: solaris # `std::process::Command::spawn` implemented without `posix_spawnp`, might have a reason
//@normalize-stderr-test: "\[0x[a-fx\d.]+\]" -> "[RANGE]"
//@normalize-stderr-test: "ALLOC\+0x[a-f0-9]+" -> "ALLOC+$$OFFSET"
//@normalize-stderr-test: "\d+ bytes" -> "$$SIZE bytes"

use std::ptr;

/// Testing undefined behaviour of posix_spawnp, when envp is not null-terminated.
fn main() {
    let path = c"echo";
    let a0 = c"echo";
    let a1 = c"test_pid_null";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];

    // envp elements
    let ev0 = c"k1=v1";
    let ev1 = c"k2=v2";
    let envp = [ev0.as_ptr() as *mut _, ev1.as_ptr() as *mut _];

    unsafe {
        // 6 args: pid, path, file_actions, attrp, argv, envp
        libc::posix_spawnp(
            //~^ ERROR: memory access failed
            /* pid_t */ ptr::null_mut(),
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ envp.as_ptr(),
        );
    }
}
