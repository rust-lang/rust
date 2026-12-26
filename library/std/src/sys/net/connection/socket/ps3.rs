#![allow(dead_code)]

use core::ffi::c_int;

use super::{getsockopt, setsockopt, socket_addr_from_c, socket_addr_to_c};
use crate::io::{self, BorrowedBuf, BorrowedCursor, IoSlice, IoSliceMut};
use crate::net::{Shutdown, SocketAddr};
use crate::sync::Arc;
use crate::sys::unsupported;
use crate::time::{Duration, Instant};
use crate::{cmp, mem, ptr};

#[expect(non_camel_case_types)]
pub type wrlen_t = usize;

pub(super) mod netc {
    use core::ffi::{c_char, c_int, c_uint, c_void};

    use ps3_sys::net;
    pub use ps3_sys::net::{
        AF_INET, IP_ADD_MEMBERSHIP, IP_DROP_MEMBERSHIP, IP_MULTICAST_LOOP, IP_MULTICAST_TTL,
        IP_TTL, IPPROTO_IP, IPPROTO_TCP, MSG_PEEK, POLLHUP, POLLOUT, SHUT_RD, SHUT_RDWR, SHUT_WR,
        SO_BROADCAST, SO_ERROR, SO_KEEPALIVE, SO_LINGER, SO_NBIO, SO_RCVTIMEO, SO_REUSEADDR,
        SO_SNDTIMEO, SOCK_DGRAM, SOCK_STREAM, SOL_SOCKET, SYS_NET_EINPROGRESS as EINPROGRESS,
        SYS_NET_EMSGSIZE as EMSGSIZE, TCP_NODELAY,
    };

    // CellOS LV2 `sys_net` is IPv4-only; these constants exist only to satisfy
    // the shared `socket/mod.rs` wrapper and fail with `EAFNOSUPPORT` at runtime.
    pub const AF_INET6: c_int = 24;
    pub const IPPROTO_IPV6: c_int = 41;
    pub const IPV6_V6ONLY: c_int = 27;
    pub const IPV6_MULTICAST_LOOP: c_int = 11;
    pub const IPV6_ADD_MEMBERSHIP: c_int = 12;
    pub const IPV6_DROP_MEMBERSHIP: c_int = 13;

    #[expect(non_camel_case_types)]
    pub type sa_family_t = u8;
    #[expect(non_camel_case_types)]
    pub type socklen_t = u32;
    #[expect(non_camel_case_types)]
    pub type time_t = i64;
    #[expect(non_camel_case_types)]
    pub type suseconds_t = i64;

    pub use ps3_sys::net::{Linger as linger, PollFd as pollfd, Timeval as timeval};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct in_addr {
        pub s_addr: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct in6_addr {
        pub s6_addr: [u8; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct sockaddr {
        pub sa_len: u8,
        pub sa_family: sa_family_t,
        pub sa_data: [c_char; 14],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct sockaddr_in {
        pub sin_len: u8,
        pub sin_family: sa_family_t,
        pub sin_port: u16,
        pub sin_addr: in_addr,
        pub sin_zero: [u8; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct sockaddr_in6 {
        pub sin6_len: u8,
        pub sin6_family: sa_family_t,
        pub sin6_port: u16,
        pub sin6_flowinfo: u32,
        pub sin6_addr: in6_addr,
        pub sin6_scope_id: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct sockaddr_storage {
        pub ss_len: u8,
        pub ss_family: sa_family_t,
        pub __pad: [u8; 30],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ip_mreq {
        pub imr_multiaddr: in_addr,
        pub imr_interface: in_addr,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ipv6_mreq {
        pub ipv6mr_multiaddr: in6_addr,
        pub ipv6mr_interface: c_uint,
    }

    #[repr(C)]
    pub struct addrinfo {
        pub ai_flags: c_int,
        pub ai_family: c_int,
        pub ai_socktype: c_int,
        pub ai_protocol: c_int,
        pub ai_addrlen: socklen_t,
        pub ai_addr: *mut sockaddr,
        pub ai_canonname: *mut c_char,
        pub ai_next: *mut addrinfo,
    }

    /// Copies a `sockaddr_in` and populates BSD `sin_len` before passing it to LV2.
    unsafe fn with_bsd_len<R>(
        addr: *const sockaddr,
        addrlen: socklen_t,
        f: impl FnOnce(*const c_void, socklen_t) -> R,
    ) -> R {
        if !addr.is_null() && addrlen as usize == size_of::<sockaddr_in>() {
            let mut sa = unsafe { addr.cast::<sockaddr_in>().read() };
            sa.sin_len = size_of::<sockaddr_in>() as u8;
            f((&raw const sa).cast(), addrlen)
        } else {
            f(addr.cast(), addrlen)
        }
    }

    pub unsafe fn socket(family: c_int, ty: c_int, protocol: c_int) -> c_int {
        unsafe { net::sys_net_bnet_socket(family, ty, protocol) }
    }

    pub unsafe fn bind(s: c_int, addr: *const sockaddr, addrlen: socklen_t) -> c_int {
        unsafe { with_bsd_len(addr, addrlen, |p, l| net::sys_net_bnet_bind(s, p, l)) }
    }

    pub unsafe fn listen(s: c_int, backlog: c_int) -> c_int {
        unsafe { net::sys_net_bnet_listen(s, backlog) }
    }

    pub unsafe fn accept(s: c_int, addr: *mut sockaddr, addrlen: *mut socklen_t) -> c_int {
        unsafe { net::sys_net_bnet_accept(s, addr.cast(), addrlen) }
    }

    pub unsafe fn connect(s: c_int, addr: *const sockaddr, addrlen: socklen_t) -> c_int {
        unsafe { with_bsd_len(addr, addrlen, |p, l| net::sys_net_bnet_connect(s, p, l)) }
    }

    pub unsafe fn getpeername(s: c_int, addr: *mut sockaddr, addrlen: *mut socklen_t) -> c_int {
        unsafe { net::sys_net_bnet_getpeername(s, addr.cast(), addrlen) }
    }

    pub unsafe fn getsockname(s: c_int, addr: *mut sockaddr, addrlen: *mut socklen_t) -> c_int {
        unsafe { net::sys_net_bnet_getsockname(s, addr.cast(), addrlen) }
    }

    pub unsafe fn getsockopt(
        s: c_int,
        level: c_int,
        optname: c_int,
        optval: *mut c_void,
        optlen: *mut socklen_t,
    ) -> c_int {
        unsafe { net::sys_net_bnet_getsockopt(s, level, optname, optval, optlen) }
    }

    pub unsafe fn setsockopt(
        s: c_int,
        level: c_int,
        optname: c_int,
        optval: *const c_void,
        optlen: socklen_t,
    ) -> c_int {
        unsafe { net::sys_net_bnet_setsockopt(s, level, optname, optval, optlen) }
    }

    pub unsafe fn send(s: c_int, buf: *const c_void, len: usize, flags: c_int) -> c_int {
        unsafe { net::sys_net_bnet_sendto(s, buf, len, flags, core::ptr::null(), 0) }
    }

    pub unsafe fn sendto(
        s: c_int,
        buf: *const c_void,
        len: usize,
        flags: c_int,
        addr: *const sockaddr,
        addrlen: socklen_t,
    ) -> c_int {
        unsafe {
            with_bsd_len(addr, addrlen, |p, l| net::sys_net_bnet_sendto(s, buf, len, flags, p, l))
        }
    }

    pub unsafe fn recvfrom(
        s: c_int,
        buf: *mut c_void,
        len: usize,
        flags: c_int,
        addr: *mut sockaddr,
        addrlen: *mut socklen_t,
    ) -> c_int {
        unsafe { net::sys_net_bnet_recvfrom(s, buf, len, flags, addr.cast(), addrlen) }
    }

    pub unsafe fn shutdown(s: c_int, how: c_int) -> c_int {
        unsafe { net::sys_net_bnet_shutdown(s, how) }
    }

    pub(super) unsafe fn poll(fds: *mut pollfd, nfds: c_int, timeout: c_int) -> c_int {
        unsafe { net::sys_net_bnet_poll(fds, nfds, timeout) }
    }

    pub unsafe fn getaddrinfo(
        _node: *const c_char,
        _service: *const c_char,
        _hints: *const addrinfo,
        _res: *mut *mut addrinfo,
    ) -> c_int {
        -1
    }

    pub unsafe fn freeaddrinfo(_res: *mut addrinfo) {}
}

pub fn cvt(ret: c_int) -> io::Result<c_int> {
    if ret < 0 { Err(io::Error::from_raw_os_error(-ret)) } else { Ok(ret) }
}

pub fn cvt_r(mut f: impl FnMut() -> c_int) -> io::Result<c_int> {
    loop {
        let ret = f();
        if ret == -ps3_sys::net::SYS_NET_EINTR {
            continue;
        }
        return cvt(ret);
    }
}

pub fn cvt_gai(_err: c_int) -> io::Result<()> {
    unsupported()
}

pub fn init() {}

#[derive(Debug)]
struct SocketFd(c_int);

impl Drop for SocketFd {
    fn drop(&mut self) {
        let _ = unsafe { ps3_sys::net::sys_net_bnet_close(self.0) };
    }
}

#[derive(Clone, Debug)]
pub struct Socket {
    inner: Arc<SocketFd>,
}

impl Socket {
    pub fn new(fam: c_int, ty: c_int) -> io::Result<Socket> {
        let fd = cvt(unsafe { netc::socket(fam, ty, 0) })?;
        Ok(Socket { inner: Arc::new(SocketFd(fd)) })
    }

    pub fn new_pair(_fam: c_int, _ty: c_int) -> io::Result<(Socket, Socket)> {
        unsupported()
    }

    pub fn connect(&self, addr: &SocketAddr) -> io::Result<()> {
        let (addr, len) = socket_addr_to_c(addr);
        cvt_r(|| unsafe { netc::connect(self.as_raw(), addr.as_ptr(), len) })?;
        Ok(())
    }

    pub fn poll_connected(&self, timeout: Duration) -> io::Result<()> {
        if timeout.is_zero() {
            return Err(io::Error::ZERO_TIMEOUT);
        }

        let mut pollfd = netc::pollfd { fd: self.as_raw(), events: netc::POLLOUT, revents: 0 };
        let start = Instant::now();

        loop {
            let elapsed = start.elapsed();
            if elapsed >= timeout {
                return Err(io::const_error!(io::ErrorKind::TimedOut, "connection timed out"));
            }

            let rem = timeout - elapsed;
            let ms = c_int::try_from(rem.as_millis()).unwrap_or(c_int::MAX).max(1);
            let ready = cvt_r(|| unsafe { netc::poll(&mut pollfd, 1, ms) })?;
            if ready == 0 {
                continue;
            }

            if pollfd.revents & netc::POLLHUP != 0 {
                let e = self.take_error()?.unwrap_or_else(|| {
                    io::const_error!(io::ErrorKind::Uncategorized, "no error set after POLLHUP")
                });
                return Err(e);
            }
            return Ok(());
        }
    }

    pub fn accept(
        &self,
        storage: *mut netc::sockaddr,
        len: *mut netc::socklen_t,
    ) -> io::Result<Socket> {
        let fd = cvt_r(|| unsafe { netc::accept(self.as_raw(), storage, len) })?;
        Ok(Socket { inner: Arc::new(SocketFd(fd)) })
    }

    pub fn duplicate(&self) -> io::Result<Socket> {
        Ok(self.clone())
    }

    fn recv_with_flags(&self, mut buf: BorrowedCursor<'_, u8>, flags: c_int) -> io::Result<()> {
        let n = cvt_r(|| unsafe {
            netc::recvfrom(
                self.as_raw(),
                buf.as_mut().as_mut_ptr().cast(),
                buf.capacity(),
                flags,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        unsafe {
            buf.advance(n as usize);
        }
        Ok(())
    }

    pub fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        let mut buf = BorrowedBuf::from(buf);
        self.recv_with_flags(buf.unfilled(), 0)?;
        Ok(buf.len())
    }

    pub fn peek(&self, buf: &mut [u8]) -> io::Result<usize> {
        let mut buf = BorrowedBuf::from(buf);
        self.recv_with_flags(buf.unfilled(), netc::MSG_PEEK)?;
        Ok(buf.len())
    }

    pub fn read_buf(&self, buf: BorrowedCursor<'_, u8>) -> io::Result<()> {
        self.recv_with_flags(buf, 0)
    }

    pub fn read_vectored(&self, bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        io::default_read_vectored(|b| self.read(b), bufs)
    }

    #[inline]
    pub fn is_read_vectored(&self) -> bool {
        false
    }

    fn recv_from_with_flags(
        &self,
        buf: &mut [u8],
        flags: c_int,
    ) -> io::Result<(usize, SocketAddr)> {
        let mut storage: netc::sockaddr_storage = unsafe { mem::zeroed() };
        let mut addrlen = size_of_val(&storage) as netc::socklen_t;

        let n = cvt_r(|| unsafe {
            netc::recvfrom(
                self.as_raw(),
                buf.as_mut_ptr().cast(),
                buf.len(),
                flags,
                (&raw mut storage).cast(),
                &mut addrlen,
            )
        })?;
        Ok((n as usize, unsafe { socket_addr_from_c(&storage, addrlen as usize)? }))
    }

    pub fn recv_from(&self, buf: &mut [u8]) -> io::Result<(usize, SocketAddr)> {
        self.recv_from_with_flags(buf, 0)
    }

    pub fn peek_from(&self, buf: &mut [u8]) -> io::Result<(usize, SocketAddr)> {
        self.recv_from_with_flags(buf, netc::MSG_PEEK)
    }

    pub fn write(&self, buf: &[u8]) -> io::Result<usize> {
        let len = cmp::min(buf.len(), c_int::MAX as usize);
        let n = cvt_r(|| unsafe { netc::send(self.as_raw(), buf.as_ptr().cast(), len, 0) })?;
        Ok(n as usize)
    }

    pub fn write_vectored(&self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        io::default_write_vectored(|b| self.write(b), bufs)
    }

    #[inline]
    pub fn is_write_vectored(&self) -> bool {
        false
    }

    pub fn set_timeout(&self, dur: Option<Duration>, kind: c_int) -> io::Result<()> {
        let timeout = match dur {
            Some(dur) => {
                if dur.is_zero() {
                    return Err(io::Error::ZERO_TIMEOUT);
                }
                let secs = cmp::min(dur.as_secs(), netc::time_t::MAX as u64) as netc::time_t;
                let mut usecs = dur.subsec_micros() as netc::suseconds_t;
                if secs == 0 && usecs == 0 {
                    usecs = 1;
                }
                netc::timeval { tv_sec: secs, tv_usec: usecs }
            }
            None => netc::timeval { tv_sec: 0, tv_usec: 0 },
        };
        unsafe { setsockopt(self, netc::SOL_SOCKET, kind, timeout) }
    }

    pub fn timeout(&self, kind: c_int) -> io::Result<Option<Duration>> {
        let raw: netc::timeval = unsafe { getsockopt(self, netc::SOL_SOCKET, kind)? };
        if raw.tv_sec == 0 && raw.tv_usec == 0 {
            Ok(None)
        } else {
            Ok(Some(Duration::new(raw.tv_sec as u64, (raw.tv_usec as u32) * 1000)))
        }
    }

    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        let how = match how {
            Shutdown::Write => netc::SHUT_WR,
            Shutdown::Read => netc::SHUT_RD,
            Shutdown::Both => netc::SHUT_RDWR,
        };
        cvt(unsafe { netc::shutdown(self.as_raw(), how) })?;
        Ok(())
    }

    pub fn set_linger(&self, linger: Option<Duration>) -> io::Result<()> {
        let linger = netc::linger {
            l_onoff: c_int::from(linger.is_some()),
            l_linger: cmp::min(linger.unwrap_or_default().as_secs(), c_int::MAX as u64) as c_int,
        };
        unsafe { setsockopt(self, netc::SOL_SOCKET, netc::SO_LINGER, linger) }
    }

    pub fn linger(&self) -> io::Result<Option<Duration>> {
        let val: netc::linger = unsafe { getsockopt(self, netc::SOL_SOCKET, netc::SO_LINGER)? };
        Ok((val.l_onoff != 0).then(|| Duration::from_secs(val.l_linger as u64)))
    }

    pub fn set_keepalive(&self, keepalive: bool) -> io::Result<()> {
        unsafe { setsockopt(self, netc::SOL_SOCKET, netc::SO_KEEPALIVE, c_int::from(keepalive)) }
    }

    pub fn keepalive(&self) -> io::Result<bool> {
        let raw: c_int = unsafe { getsockopt(self, netc::SOL_SOCKET, netc::SO_KEEPALIVE)? };
        Ok(raw != 0)
    }

    pub fn set_nodelay(&self, nodelay: bool) -> io::Result<()> {
        unsafe { setsockopt(self, netc::IPPROTO_TCP, netc::TCP_NODELAY, c_int::from(nodelay)) }
    }

    pub fn nodelay(&self) -> io::Result<bool> {
        let raw: c_int = unsafe { getsockopt(self, netc::IPPROTO_TCP, netc::TCP_NODELAY)? };
        Ok(raw != 0)
    }

    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        unsafe { setsockopt(self, netc::SOL_SOCKET, netc::SO_NBIO, c_int::from(nonblocking)) }
    }

    pub fn take_error(&self) -> io::Result<Option<io::Error>> {
        let raw: c_int = unsafe { getsockopt(self, netc::SOL_SOCKET, netc::SO_ERROR)? };
        if raw == 0 { Ok(None) } else { Ok(Some(io::Error::from_raw_os_error(raw))) }
    }

    pub fn as_raw(&self) -> c_int {
        self.inner.0
    }
}
