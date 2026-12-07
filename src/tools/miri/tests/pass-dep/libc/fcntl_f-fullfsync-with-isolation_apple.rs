//@only-target: apple # F_FULLFSYNC only on apple systems
//@compile-flags: -Zmiri-isolation-error=warn-nobacktrace

#[path = "../../utils/libc.rs"]
#[macro_use]
mod libc_utils;

fn main() {
    // test `fcntl(F_FULLFSYNC)` with isolation
    unsafe {
        errno_check_err!(libc::fcntl(1, libc::F_FULLFSYNC, 0), libc::EPERM);
    }
}
