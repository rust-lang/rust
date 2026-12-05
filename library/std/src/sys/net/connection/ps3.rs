use ps3_sys::net;

use super::each_addr;
use crate::io::{self, BorrowedCursor, ErrorKind, IoSlice, IoSliceMut};
use crate::mem::{MaybeUninit, size_of};
use crate::net::{Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, SocketAddrV4, ToSocketAddrs};
use crate::sync::Arc;
use crate::sys::unsupported;
use crate::time::Duration;
use crate::{fmt, ptr};

fn net_error(errno: i32) -> io::Error {
    let kind = match errno {
        net::SYS_NET_EPERM | net::SYS_NET_EACCES => ErrorKind::PermissionDenied,
        net::SYS_NET_ENOENT => ErrorKind::NotFound,
        net::SYS_NET_EINTR => ErrorKind::Interrupted,
        net::SYS_NET_ENOMEM => ErrorKind::OutOfMemory,
        net::SYS_NET_EBUSY => ErrorKind::ResourceBusy,
        net::SYS_NET_EINVAL | net::SYS_NET_EBADF | net::SYS_NET_ENOTSOCK => ErrorKind::InvalidInput,
        net::SYS_NET_EPIPE => ErrorKind::BrokenPipe,
        net::SYS_NET_EAGAIN => ErrorKind::WouldBlock,
        net::SYS_NET_EADDRINUSE => ErrorKind::AddrInUse,
        net::SYS_NET_EADDRNOTAVAIL => ErrorKind::AddrNotAvailable,
        net::SYS_NET_ENETDOWN => ErrorKind::NetworkDown,
        net::SYS_NET_ENETUNREACH => ErrorKind::NetworkUnreachable,
        net::SYS_NET_ECONNABORTED => ErrorKind::ConnectionAborted,
        net::SYS_NET_ECONNRESET => ErrorKind::ConnectionReset,
        net::SYS_NET_ENOTCONN => ErrorKind::NotConnected,
        net::SYS_NET_ETIMEDOUT => ErrorKind::TimedOut,
        net::SYS_NET_ECONNREFUSED => ErrorKind::ConnectionRefused,
        net::SYS_NET_EHOSTUNREACH => ErrorKind::HostUnreachable,
        net::SYS_NET_EOPNOTSUPP | net::SYS_NET_EAFNOSUPPORT | net::SYS_NET_ENOPROTOOPT => {
            ErrorKind::Unsupported
        }
        _ => ErrorKind::Uncategorized,
    };
    io::Error::new(kind, crate::format!("sys_net error {errno}"))
}

fn cvt(ret: i32) -> io::Result<i32> {
    if ret < 0 { Err(net_error(ret.wrapping_neg())) } else { Ok(ret) }
}

fn cvt_r(mut f: impl FnMut() -> i32) -> io::Result<i32> {
    loop {
        let ret = f();
        if ret == -net::SYS_NET_EINTR {
            continue;
        }
        return cvt(ret);
    }
}

fn to_sockaddr(addr: &SocketAddr) -> io::Result<net::SockAddrIn> {
    match addr {
        SocketAddr::V4(v4) => Ok(net::SockAddrIn {
            sin_len: size_of::<net::SockAddrIn>() as u8,
            sin_family: net::AF_INET as u8,
            sin_port: v4.port().to_be(),
            sin_addr: u32::from_be_bytes(v4.ip().octets()),
            sin_zero: [0; 8],
        }),
        SocketAddr::V6(_) => unsupported(),
    }
}

fn from_sockaddr(sa: &net::SockAddrIn) -> io::Result<SocketAddr> {
    if i32::from(sa.sin_family) != net::AF_INET {
        return Err(io::const_error!(ErrorKind::InvalidData, "unexpected address family"));
    }
    let ip = Ipv4Addr::from(sa.sin_addr.to_be_bytes());
    let port = u16::from_be(sa.sin_port);
    Ok(SocketAddr::V4(SocketAddrV4::new(ip, port)))
}

struct Socket {
    fd: i32,
}

impl Socket {
    fn new(ty: i32, proto: i32) -> io::Result<Self> {
        let fd = cvt(unsafe { net::sys_net_bnet_socket(net::AF_INET, ty, proto) })?;
        Ok(Self { fd })
    }

    fn setsockopt<T>(&self, level: i32, optname: i32, val: T) -> io::Result<()> {
        cvt(unsafe {
            net::sys_net_bnet_setsockopt(
                self.fd,
                level,
                optname,
                (&raw const val).cast(),
                size_of::<T>() as u32,
            )
        })?;
        Ok(())
    }

    fn getsockopt<T: Copy>(&self, level: i32, optname: i32) -> io::Result<T> {
        let mut val = MaybeUninit::<T>::zeroed();
        let mut len = size_of::<T>() as u32;

        cvt(unsafe {
            net::sys_net_bnet_getsockopt(self.fd, level, optname, val.as_mut_ptr().cast(), &mut len)
        })?;

        if len != size_of::<T>() as u32 {
            return Err(io::Error::from(ErrorKind::InvalidData));
        }

        Ok(unsafe { val.assume_init() })
    }

    fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.setsockopt(net::SOL_SOCKET, net::SO_NBIO, i32::from(nonblocking))
    }

    fn set_timeout(&self, dur: Option<Duration>, optname: i32) -> io::Result<()> {
        let tv = match dur {
            Some(dur) => {
                if dur.is_zero() {
                    return Err(io::const_error!(
                        ErrorKind::InvalidInput,
                        "cannot set a 0 duration timeout"
                    ));
                }
                let mut secs = i64::try_from(dur.as_secs()).unwrap_or(i64::MAX);
                let mut usecs = i64::from(dur.subsec_micros());
                if secs == 0 && usecs == 0 {
                    usecs = 1;
                }
                if secs < 0 {
                    secs = 0;
                }
                net::Timeval { tv_sec: secs, tv_usec: usecs }
            }
            None => net::Timeval { tv_sec: 0, tv_usec: 0 },
        };
        self.setsockopt(net::SOL_SOCKET, optname, tv)
    }

    fn timeout(&self, optname: i32) -> io::Result<Option<Duration>> {
        let tv: net::Timeval = self.getsockopt(net::SOL_SOCKET, optname)?;
        if tv.tv_sec == 0 && tv.tv_usec == 0 {
            Ok(None)
        } else {
            let tv_sec =
                u64::try_from(tv.tv_sec).map_err(|_| io::Error::from(ErrorKind::InvalidData))?;
            let tv_usec =
                u64::try_from(tv.tv_usec).map_err(|_| io::Error::from(ErrorKind::InvalidData))?;

            let res = Duration::from_secs(tv_sec)
                .checked_add(Duration::from_micros(tv_usec))
                .ok_or_else(|| io::Error::from(ErrorKind::InvalidData))?;

            Ok(Some(res))
        }
    }

    fn take_error(&self) -> io::Result<Option<io::Error>> {
        let err: i32 = self.getsockopt(net::SOL_SOCKET, net::SO_ERROR)?;
        if err == 0 { Ok(None) } else { Ok(Some(net_error(err))) }
    }

    fn socket_addr(&self) -> io::Result<SocketAddr> {
        let mut sa = net::SockAddrIn::default();
        let mut len = size_of::<net::SockAddrIn>() as u32;
        cvt(unsafe { net::sys_net_bnet_getsockname(self.fd, (&raw mut sa).cast(), &mut len) })?;
        from_sockaddr(&sa)
    }

    fn peer_addr(&self) -> io::Result<SocketAddr> {
        let mut sa = net::SockAddrIn::default();
        let mut len = size_of::<net::SockAddrIn>() as u32;
        cvt(unsafe { net::sys_net_bnet_getpeername(self.fd, (&raw mut sa).cast(), &mut len) })?;
        from_sockaddr(&sa)
    }

    fn recv_with_flags(&self, buf: &mut [u8], flags: i32) -> io::Result<usize> {
        let n = cvt_r(|| unsafe {
            net::sys_net_bnet_recvfrom(
                self.fd,
                buf.as_mut_ptr().cast(),
                buf.len().min(i32::MAX as usize),
                flags,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        Ok(n as usize)
    }

    fn send_with_flags(&self, buf: &[u8], flags: i32) -> io::Result<usize> {
        let n = cvt_r(|| unsafe {
            net::sys_net_bnet_sendto(
                self.fd,
                buf.as_ptr().cast(),
                buf.len().min(i32::MAX as usize),
                flags,
                ptr::null(),
                0,
            )
        })?;
        Ok(n as usize)
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        let _ = unsafe { net::sys_net_bnet_close(self.fd) };
    }
}

impl fmt::Debug for Socket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Socket").field("fd", &self.fd).finish()
    }
}

pub struct TcpStream {
    inner: Arc<Socket>,
}

impl TcpStream {
    pub fn connect<A: ToSocketAddrs>(addr: A) -> io::Result<TcpStream> {
        each_addr(addr, |addr| {
            let sa = to_sockaddr(addr)?;
            let sock = Socket::new(net::SOCK_STREAM, net::IPPROTO_TCP)?;
            cvt_r(|| unsafe {
                net::sys_net_bnet_connect(
                    sock.fd,
                    (&raw const sa).cast(),
                    size_of::<net::SockAddrIn>() as u32,
                )
            })?;
            Ok(TcpStream { inner: Arc::new(sock) })
        })
    }

    pub fn connect_timeout(addr: &SocketAddr, timeout: Duration) -> io::Result<TcpStream> {
        if timeout.is_zero() {
            return Err(io::const_error!(
                ErrorKind::InvalidInput,
                "cannot set a 0 duration timeout"
            ));
        }
        let sa = to_sockaddr(addr)?;
        let sock = Socket::new(net::SOCK_STREAM, net::IPPROTO_TCP)?;
        sock.set_nonblocking(true)?;
        let res = unsafe {
            net::sys_net_bnet_connect(
                sock.fd,
                (&raw const sa).cast(),
                size_of::<net::SockAddrIn>() as u32,
            )
        };
        if res < 0 && -res != net::SYS_NET_EINPROGRESS {
            return Err(net_error(-res));
        }
        if res < 0 {
            let ms = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX).max(1);
            let mut pfd = net::PollFd { fd: sock.fd, events: net::POLLOUT, revents: 0 };
            let ready = cvt_r(|| unsafe { net::sys_net_bnet_poll(&mut pfd, 1, ms) })?;
            if ready == 0 {
                return Err(io::const_error!(ErrorKind::TimedOut, "connection timed out"));
            }
            if let Some(err) = sock.take_error()? {
                return Err(err);
            }
        }
        sock.set_nonblocking(false)?;
        Ok(TcpStream { inner: Arc::new(sock) })
    }

    pub fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_timeout(dur, net::SO_RCVTIMEO)
    }

    pub fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_timeout(dur, net::SO_SNDTIMEO)
    }

    pub fn read_timeout(&self) -> io::Result<Option<Duration>> {
        self.inner.timeout(net::SO_RCVTIMEO)
    }

    pub fn write_timeout(&self) -> io::Result<Option<Duration>> {
        self.inner.timeout(net::SO_SNDTIMEO)
    }

    pub fn peek(&self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.recv_with_flags(buf, net::MSG_PEEK)
    }

    pub fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.recv_with_flags(buf, 0)
    }

    pub fn read_buf(&self, mut cursor: BorrowedCursor<'_, u8>) -> io::Result<()> {
        let n = cvt_r(|| unsafe {
            net::sys_net_bnet_recvfrom(
                self.inner.fd,
                cursor.as_mut().as_mut_ptr().cast(),
                cursor.capacity().min(i32::MAX as usize),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        unsafe {
            cursor.advance(n as usize);
        }
        Ok(())
    }

    pub fn read_vectored(&self, bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        io::default_read_vectored(|b| self.read(b), bufs)
    }

    pub fn is_read_vectored(&self) -> bool {
        false
    }

    pub fn write(&self, buf: &[u8]) -> io::Result<usize> {
        self.inner.send_with_flags(buf, 0)
    }

    pub fn write_vectored(&self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        io::default_write_vectored(|b| self.write(b), bufs)
    }

    pub fn is_write_vectored(&self) -> bool {
        false
    }

    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        self.inner.peer_addr()
    }

    pub fn socket_addr(&self) -> io::Result<SocketAddr> {
        self.inner.socket_addr()
    }

    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        let how = match how {
            Shutdown::Read => net::SHUT_RD,
            Shutdown::Write => net::SHUT_WR,
            Shutdown::Both => net::SHUT_RDWR,
        };
        cvt(unsafe { net::sys_net_bnet_shutdown(self.inner.fd, how) })?;
        Ok(())
    }

    pub fn duplicate(&self) -> io::Result<TcpStream> {
        Ok(TcpStream { inner: Arc::clone(&self.inner) })
    }

    pub fn set_linger(&self, linger: Option<Duration>) -> io::Result<()> {
        let val = match linger {
            Some(d) => {
                net::Linger { l_onoff: 1, l_linger: i32::try_from(d.as_secs()).unwrap_or(i32::MAX) }
            }
            None => net::Linger { l_onoff: 0, l_linger: 0 },
        };
        self.inner.setsockopt(net::SOL_SOCKET, net::SO_LINGER, val)
    }

    pub fn linger(&self) -> io::Result<Option<Duration>> {
        let val: net::Linger = self.inner.getsockopt(net::SOL_SOCKET, net::SO_LINGER)?;
        if val.l_onoff == 0 { Ok(None) } else { Ok(Some(Duration::from_secs(val.l_linger as u64))) }
    }

    pub fn set_keepalive(&self, keepalive: bool) -> io::Result<()> {
        self.inner.setsockopt(net::SOL_SOCKET, net::SO_KEEPALIVE, i32::from(keepalive))
    }

    pub fn keepalive(&self) -> io::Result<bool> {
        let val: i32 = self.inner.getsockopt(net::SOL_SOCKET, net::SO_KEEPALIVE)?;
        Ok(val != 0)
    }

    pub fn set_nodelay(&self, nodelay: bool) -> io::Result<()> {
        self.inner.setsockopt(net::IPPROTO_TCP, net::TCP_NODELAY, i32::from(nodelay))
    }

    pub fn nodelay(&self) -> io::Result<bool> {
        let val: i32 = self.inner.getsockopt(net::IPPROTO_TCP, net::TCP_NODELAY)?;
        Ok(val != 0)
    }

    pub fn set_ttl(&self, ttl: u32) -> io::Result<()> {
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_TTL, ttl as i32)
    }

    pub fn ttl(&self) -> io::Result<u32> {
        let val: i32 = self.inner.getsockopt(net::IPPROTO_IP, net::IP_TTL)?;
        Ok(val as u32)
    }

    pub fn set_hop_limit_v6(&self, _: u8) -> io::Result<()> {
        unsupported()
    }

    pub fn hop_limit_v6(&self) -> io::Result<u8> {
        unsupported()
    }

    pub fn take_error(&self) -> io::Result<Option<io::Error>> {
        self.inner.take_error()
    }

    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }
}

impl fmt::Debug for TcpStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TcpStream").field("fd", &self.inner.fd).finish()
    }
}

pub struct TcpListener {
    inner: Arc<Socket>,
}

impl TcpListener {
    pub fn bind<A: ToSocketAddrs>(addr: A) -> io::Result<TcpListener> {
        each_addr(addr, |addr| {
            let sa = to_sockaddr(addr)?;
            let sock = Socket::new(net::SOCK_STREAM, net::IPPROTO_TCP)?;
            let _ = sock.setsockopt(net::SOL_SOCKET, net::SO_REUSEADDR, 1_i32);
            cvt(unsafe {
                net::sys_net_bnet_bind(
                    sock.fd,
                    (&raw const sa).cast(),
                    size_of::<net::SockAddrIn>() as u32,
                )
            })?;
            cvt(unsafe { net::sys_net_bnet_listen(sock.fd, 128) })?;
            Ok(TcpListener { inner: Arc::new(sock) })
        })
    }

    pub fn socket_addr(&self) -> io::Result<SocketAddr> {
        self.inner.socket_addr()
    }

    pub fn accept(&self) -> io::Result<(TcpStream, SocketAddr)> {
        let mut sa = net::SockAddrIn::default();
        let mut len = size_of::<net::SockAddrIn>() as u32;
        let fd = cvt_r(|| unsafe {
            net::sys_net_bnet_accept(self.inner.fd, (&raw mut sa).cast(), &mut len)
        })?;
        let sock = Socket { fd };
        let addr = from_sockaddr(&sa)?;
        Ok((TcpStream { inner: Arc::new(sock) }, addr))
    }

    pub fn duplicate(&self) -> io::Result<TcpListener> {
        Ok(TcpListener { inner: Arc::clone(&self.inner) })
    }

    pub fn set_ttl(&self, ttl: u32) -> io::Result<()> {
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_TTL, ttl as i32)
    }

    pub fn ttl(&self) -> io::Result<u32> {
        let val: i32 = self.inner.getsockopt(net::IPPROTO_IP, net::IP_TTL)?;
        Ok(val as u32)
    }

    pub fn set_hop_limit_v6(&self, _: u8) -> io::Result<()> {
        unsupported()
    }

    pub fn hop_limit_v6(&self) -> io::Result<u8> {
        unsupported()
    }

    pub fn set_only_v6(&self, _: bool) -> io::Result<()> {
        unsupported()
    }

    pub fn only_v6(&self) -> io::Result<bool> {
        unsupported()
    }

    pub fn take_error(&self) -> io::Result<Option<io::Error>> {
        self.inner.take_error()
    }

    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }
}

impl fmt::Debug for TcpListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TcpListener").field("fd", &self.inner.fd).finish()
    }
}

pub struct UdpSocket {
    inner: Arc<Socket>,
}

impl UdpSocket {
    pub fn bind<A: ToSocketAddrs>(addr: A) -> io::Result<UdpSocket> {
        each_addr(addr, |addr| {
            let sa = to_sockaddr(addr)?;
            let sock = Socket::new(net::SOCK_DGRAM, net::IPPROTO_UDP)?;
            cvt(unsafe {
                net::sys_net_bnet_bind(
                    sock.fd,
                    (&raw const sa).cast(),
                    size_of::<net::SockAddrIn>() as u32,
                )
            })?;
            Ok(UdpSocket { inner: Arc::new(sock) })
        })
    }

    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        self.inner.peer_addr()
    }

    pub fn socket_addr(&self) -> io::Result<SocketAddr> {
        self.inner.socket_addr()
    }

    fn recv_from_with_flags(&self, buf: &mut [u8], flags: i32) -> io::Result<(usize, SocketAddr)> {
        let mut sa = net::SockAddrIn::default();
        let mut len = size_of::<net::SockAddrIn>() as u32;
        let n = cvt_r(|| unsafe {
            net::sys_net_bnet_recvfrom(
                self.inner.fd,
                buf.as_mut_ptr().cast(),
                buf.len().min(i32::MAX as usize),
                flags,
                (&raw mut sa).cast(),
                &mut len,
            )
        })?;
        Ok((n as usize, from_sockaddr(&sa)?))
    }

    pub fn recv_from(&self, buf: &mut [u8]) -> io::Result<(usize, SocketAddr)> {
        self.recv_from_with_flags(buf, 0)
    }

    pub fn peek_from(&self, buf: &mut [u8]) -> io::Result<(usize, SocketAddr)> {
        self.recv_from_with_flags(buf, net::MSG_PEEK)
    }

    pub fn send_to(&self, buf: &[u8], dst: &SocketAddr) -> io::Result<usize> {
        let sa = to_sockaddr(dst)?;
        let n = cvt_r(|| unsafe {
            net::sys_net_bnet_sendto(
                self.inner.fd,
                buf.as_ptr().cast(),
                buf.len().min(i32::MAX as usize),
                0,
                (&raw const sa).cast(),
                size_of::<net::SockAddrIn>() as u32,
            )
        })?;
        Ok(n as usize)
    }

    pub fn duplicate(&self) -> io::Result<UdpSocket> {
        Ok(UdpSocket { inner: Arc::clone(&self.inner) })
    }

    pub fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_timeout(dur, net::SO_RCVTIMEO)
    }

    pub fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_timeout(dur, net::SO_SNDTIMEO)
    }

    pub fn read_timeout(&self) -> io::Result<Option<Duration>> {
        self.inner.timeout(net::SO_RCVTIMEO)
    }

    pub fn write_timeout(&self) -> io::Result<Option<Duration>> {
        self.inner.timeout(net::SO_SNDTIMEO)
    }

    pub fn set_broadcast(&self, broadcast: bool) -> io::Result<()> {
        self.inner.setsockopt(net::SOL_SOCKET, net::SO_BROADCAST, i32::from(broadcast))
    }

    pub fn broadcast(&self) -> io::Result<bool> {
        let val: i32 = self.inner.getsockopt(net::SOL_SOCKET, net::SO_BROADCAST)?;
        Ok(val != 0)
    }

    pub fn set_multicast_loop_v4(&self, multicast_loop_v4: bool) -> io::Result<()> {
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_MULTICAST_LOOP, u8::from(multicast_loop_v4))
    }

    pub fn multicast_loop_v4(&self) -> io::Result<bool> {
        let val: u8 = self.inner.getsockopt(net::IPPROTO_IP, net::IP_MULTICAST_LOOP)?;
        Ok(val != 0)
    }

    pub fn set_multicast_ttl_v4(&self, multicast_ttl_v4: u32) -> io::Result<()> {
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_MULTICAST_TTL, multicast_ttl_v4 as u8)
    }

    pub fn multicast_ttl_v4(&self) -> io::Result<u32> {
        let val: u8 = self.inner.getsockopt(net::IPPROTO_IP, net::IP_MULTICAST_TTL)?;
        Ok(u32::from(val))
    }

    pub fn set_multicast_loop_v6(&self, _: bool) -> io::Result<()> {
        unsupported()
    }

    pub fn multicast_loop_v6(&self) -> io::Result<bool> {
        unsupported()
    }

    pub fn join_multicast_v4(&self, multiaddr: &Ipv4Addr, interface: &Ipv4Addr) -> io::Result<()> {
        let mreq = net::IpMreq {
            imr_multiaddr: u32::from_be_bytes(multiaddr.octets()),
            imr_interface: u32::from_be_bytes(interface.octets()),
        };
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_ADD_MEMBERSHIP, mreq)
    }

    pub fn join_multicast_v6(&self, _: &Ipv6Addr, _: u32) -> io::Result<()> {
        unsupported()
    }

    pub fn leave_multicast_v4(&self, multiaddr: &Ipv4Addr, interface: &Ipv4Addr) -> io::Result<()> {
        let mreq = net::IpMreq {
            imr_multiaddr: u32::from_be_bytes(multiaddr.octets()),
            imr_interface: u32::from_be_bytes(interface.octets()),
        };
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_DROP_MEMBERSHIP, mreq)
    }

    pub fn leave_multicast_v6(&self, _: &Ipv6Addr, _: u32) -> io::Result<()> {
        unsupported()
    }

    pub fn set_ttl(&self, ttl: u32) -> io::Result<()> {
        self.inner.setsockopt(net::IPPROTO_IP, net::IP_TTL, ttl as i32)
    }

    pub fn ttl(&self) -> io::Result<u32> {
        let val: i32 = self.inner.getsockopt(net::IPPROTO_IP, net::IP_TTL)?;
        Ok(val as u32)
    }

    pub fn set_hop_limit_v6(&self, _: u8) -> io::Result<()> {
        unsupported()
    }

    pub fn hop_limit_v6(&self) -> io::Result<u8> {
        unsupported()
    }

    pub fn set_multicast_hop_limit_v6(&self, _: u8) -> io::Result<()> {
        unsupported()
    }

    pub fn multicast_hop_limit_v6(&self) -> io::Result<u8> {
        unsupported()
    }

    pub fn take_error(&self) -> io::Result<Option<io::Error>> {
        self.inner.take_error()
    }

    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }

    pub fn recv(&self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.recv_with_flags(buf, 0)
    }

    pub fn peek(&self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.recv_with_flags(buf, net::MSG_PEEK)
    }

    pub fn send(&self, buf: &[u8]) -> io::Result<usize> {
        self.inner.send_with_flags(buf, 0)
    }

    pub fn connect<A: ToSocketAddrs>(&self, addr: A) -> io::Result<()> {
        each_addr(addr, |addr| {
            let sa = to_sockaddr(addr)?;
            cvt_r(|| unsafe {
                net::sys_net_bnet_connect(
                    self.inner.fd,
                    (&raw const sa).cast(),
                    size_of::<net::SockAddrIn>() as u32,
                )
            })?;
            Ok(())
        })
    }
}

impl fmt::Debug for UdpSocket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UdpSocket").field("fd", &self.inner.fd).finish()
    }
}

pub struct LookupHost(!);

impl Iterator for LookupHost {
    type Item = SocketAddr;
    fn next(&mut self) -> Option<SocketAddr> {
        self.0
    }
}

pub fn lookup_host(_host: &str, _port: u16) -> io::Result<LookupHost> {
    unsupported()
}
