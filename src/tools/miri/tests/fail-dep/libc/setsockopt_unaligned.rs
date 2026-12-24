//@ignore-target: windows # No libc socket on Windows
//@compile-flags: -Zmiri-disable-isolation

#[path = "../../utils/libc.rs"]
mod libc_utils;

use libc_utils::*;

fn main() {
    let sockfd =
        unsafe { errno_result(libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0)).unwrap() };

    let buffer = [42i32; 2];

    unsafe {
        libc::setsockopt(
            //~^ERROR: accessing memory based on pointer with alignment
            sockfd,
            libc::SOL_SOCKET,
            libc::SO_KEEPALIVE,
            // We make the pointer unaligned by adding a single byte offset.
            buffer.as_ptr().byte_add(1).cast(),
            size_of::<i32>() as libc::socklen_t,
        );
    }
}
