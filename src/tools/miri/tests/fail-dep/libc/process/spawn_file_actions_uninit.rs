//@compile-flags: -Zmiri-disable-isolation
//@ignore-target: windows android # No posix_spawnp
//@ignore-target: solaris # `std::process::Command::spawn` implemented without `posix_spawnp`, might have a reason

use std::mem::MaybeUninit;
use std::ptr;

/// Test that passing an uninitialized `posix_spawn_file_actions_t` to `posix_spawnp` is UB.
fn main() {
    let path = c"echo";
    let argv = [path.as_ptr() as *mut _, ptr::null_mut()];
    let file_actions = MaybeUninit::<libc::posix_spawn_file_actions_t>::uninit();

    unsafe {
        libc::posix_spawnp(
            //~^ ERROR: has not been initialized
            /* pid */ ptr::null_mut(),
            /* path */ path.as_ptr(),
            /* file_actions */ file_actions.as_ptr(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
    }
}
