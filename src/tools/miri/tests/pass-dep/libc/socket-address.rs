//@ignore-target: windows # No libc socket on Windows
//@compile-flags: -Zmiri-disable-isolation
//@normalize-stderr-test: "address resolution failed: .*" -> "address resolution failed: $$MSG"
//@run-native: ignore-output

#[path = "../../utils/libc.rs"]
mod libc_utils;
#[path = "../../utils/mod.rs"]
mod utils;

use std::ffi::CString;
use std::ptr;

use libc_utils::*;

fn main() {
    test_getaddrinfo_freeaddrinfo();
    test_invalid();
}

/// Test doing address resolution using the `getaddrinfo` syscall.
/// This also tests freeing the address linked list using `freeaddrinfo`.
fn test_getaddrinfo_freeaddrinfo() {
    let node_c_str = CString::new("localhost").unwrap();
    let service_c_str = CString::new("8080").unwrap();

    let mut hints: libc::addrinfo = unsafe { std::mem::zeroed() };
    hints.ai_socktype = libc::SOCK_STREAM;
    let mut res: *mut libc::addrinfo = ptr::null_mut();
    unsafe {
        errno_check(libc::getaddrinfo(
            node_c_str.as_ptr(),
            service_c_str.as_ptr(),
            &hints,
            &mut res,
        ));
    }
    let start = res;
    let mut addr_count_v4 = 0;
    let mut addr_count_v6 = 0;

    loop {
        unsafe {
            let Some(cur) = res.as_ref() else {
                // It's a null pointer so we're at the end of the linked list.
                break;
            };

            match (*cur).ai_family as libc::c_int {
                libc::AF_INET => {
                    addr_count_v4 += 1;
                    let (_, addr) = net::sockname_ipv4(|storage, len| {
                        *(storage as *mut libc::sockaddr_in) = *cur.ai_addr.cast();
                        *len = (*res).ai_addrlen;
                        0
                    })
                    .unwrap();

                    let localhost_ipv4 = net::sock_addr_ipv4(net::IPV4_LOCALHOST, 8080);
                    assert_eq!(localhost_ipv4.sin_family, addr.sin_family);
                    assert_eq!(localhost_ipv4.sin_port, addr.sin_port);
                    assert_eq!(localhost_ipv4.sin_addr.s_addr, addr.sin_addr.s_addr);
                }
                libc::AF_INET6 => {
                    addr_count_v6 += 1;
                    let (_, addr) = net::sockname_ipv6(|storage, len| {
                        *(storage as *mut libc::sockaddr_in6) = *cur.ai_addr.cast();
                        *len = (*res).ai_addrlen;
                        0
                    })
                    .unwrap();

                    let localhost_ipv6 = net::sock_addr_ipv6(net::IPV6_LOCALHOST, 8080);
                    assert_eq!(localhost_ipv6.sin6_family, addr.sin6_family);
                    assert_eq!(localhost_ipv6.sin6_port, addr.sin6_port);
                    assert_eq!(localhost_ipv6.sin6_flowinfo, addr.sin6_flowinfo);
                    assert_eq!(localhost_ipv6.sin6_scope_id, addr.sin6_scope_id);
                    assert_eq!(localhost_ipv6.sin6_addr.s6_addr, addr.sin6_addr.s6_addr);
                }
                family => panic!("unexpected address family: {family}"),
            }

            res = cur.ai_next;
        }
    }

    // We expect an IPv4 and an IPv6 address.
    assert!(addr_count_v4 == 1 && addr_count_v6 == 1);

    unsafe {
        libc::freeaddrinfo(start.cast());
    }
}

fn test_invalid() {
    let node_c_str = c"this-is-not-a-valid-address";
    let service_c_str = c"8080";

    let mut hints: libc::addrinfo = unsafe { std::mem::zeroed() };
    hints.ai_socktype = libc::SOCK_STREAM;
    let mut res: *mut libc::addrinfo = ptr::null_mut();
    let retval =
        unsafe { libc::getaddrinfo(node_c_str.as_ptr(), service_c_str.as_ptr(), &hints, &mut res) };

    // Miri returns a system error as we cannot configure out the actual error.
    if cfg!(miri) {
        assert_eq!(retval, libc::EAI_SYSTEM);
        // Last error should be a generic protocol error.
        assert_eq!(errno(), libc::EPROTO);
    } else {
        std::assert_matches!(retval, libc::EAI_NONAME | libc::EAI_AGAIN);
    }
}
