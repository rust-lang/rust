//@ignore-target: windows android # No posix_spawnp
//@compile-flags: -Zmiri-disable-isolation

use std::ptr;

fn main() {
    let path = c"echo";
    let argv: [*mut libc::c_char; 1] = [ptr::null_mut()];

    unsafe {
        libc::posix_spawnp(
            //~^ ERROR: unsupported operation
            /* pid */ ptr::null_mut(),
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
    }
}
