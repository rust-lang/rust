//@only-target: linux android
//@compile-flags: -Zmiri-disable-isolation -Zmiri-fixed-schedule
//@only-host: linux android
//@run-native

#[path = "../../utils/libc.rs"]
#[macro_use]
mod libc_utils;
#[path = "../../utils/mod.rs"]
mod utils;

use libc_utils::*;

fn main() {
    test_sockopt_quickack();
}

/// Test setting and reading the TCP_REUSEADDR socket option.
fn test_sockopt_quickack() {
    let (server_sockfd, addr) = net::make_tcp_listener_ipv4().unwrap();
    let client_sockfd =
        unsafe { errno_result(libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0)).unwrap() };

    net::connect_ipv4(client_sockfd, addr).unwrap();
    let (_peerfd, _) = net::accept_ipv4(server_sockfd).unwrap();

    net::setsockopt(client_sockfd, libc::IPPROTO_TCP, libc::TCP_QUICKACK, true as libc::c_int)
        .unwrap();
    let reuseaddr =
        net::getsockopt::<libc::c_int>(client_sockfd, libc::IPPROTO_TCP, libc::TCP_QUICKACK)
            .unwrap();
    assert_ne!(reuseaddr, 0);

    net::setsockopt(client_sockfd, libc::IPPROTO_TCP, libc::TCP_QUICKACK, false as libc::c_int)
        .unwrap();
    let reuseaddr =
        net::getsockopt::<libc::c_int>(client_sockfd, libc::IPPROTO_TCP, libc::TCP_QUICKACK)
            .unwrap();
    assert_eq!(reuseaddr, 0);
}
