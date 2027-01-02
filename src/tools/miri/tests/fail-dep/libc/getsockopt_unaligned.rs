//@ignore-target: windows # No libc socket on Windows
//@compile-flags: -Zmiri-disable-isolation

#[path = "../../utils/libc.rs"]
mod libc_utils;

use libc_utils::*;

fn main() {
    let sockfd =
        unsafe { errno_result(libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0)).unwrap() };

    let mut buffer = [42i32; 2];
    let mut length = 0 as libc::socklen_t;

    unsafe {
        libc::getsockopt(
            //~^ERROR: accessing memory with alignment
            sockfd,
            libc::SOL_SOCKET,
            libc::SO_KEEPALIVE,
            // We make the pointer unaligned by adding a single byte offset.
            buffer.as_mut_ptr().byte_add(1).cast(),
            &mut length,
        );
    }
}
