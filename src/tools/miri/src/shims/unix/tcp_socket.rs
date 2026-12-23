use std::cell::{Cell, RefCell, RefMut};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, SocketAddrV4, SocketAddrV6};
use std::sync::atomic;
use std::time::Duration;
use std::{io, mem};

use mio::event::Source;
use mio::net::{TcpListener, TcpStream};
use rustc_const_eval::interpret::{InterpResult, interp_ok};
use rustc_middle::throw_unsup_format;
use rustc_target::spec::Os;

use crate::helpers::Flags;
use crate::shims::files::{
    EvalContextExt as _, FdNum, FileDescription, FileDescriptionRef, FileDescriptorFlags,
};
use crate::shims::unix::UnixFileDescription;
use crate::shims::unix::socket::{
    EvalContextExt, UnixSocketFileDescription, socket_action_deadline,
};
use crate::*;

/// On Linux a TCP socket is initally in the TCP_CLOSE state:
/// See <https://github.com/torvalds/linux/blob/cee9395/net/core/sock.c#L3753>
/// For a socket in this state, (E)POLLHUP is reported:
/// See <https://github.com/torvalds/linux/blob/980a813/net/ipv4/tcp.c#L581-L582>
/// Additionally, because the write buffer is initially empty and the socket is not
/// shut down, (E)POLLOUT is also reported for freshly created TCP sockets:
/// See <https://github.com/torvalds/linux/blob/980a813/net/ipv4/tcp.c#L602>
///
/// These events are reported when the "write closed" and "writable" readiness of
/// our generic [`Readiness`] struct are set. Because the TCP socket is only added
/// to the blocking I/O manager after it is connected or listening, we manually set
/// this initial readiness.
const INITIAL_TCP_SOCKET_READINESS: Readiness =
    Readiness { writable: true, write_closed: true, ..Readiness::EMPTY };

#[derive(Debug)]
enum SocketState {
    /// No syscall after `socket` has been made.
    Initial(socket2::Socket),
    /// The `listen` syscall has been called on the socket.
    /// This is reachable from the [`SocketState::Initial`] and the
    /// [`SocketState::Listening`] states.
    Listening(TcpListener),
    /// The `connect` syscall has been called and we weren't yet able
    /// to ensure the connection is established. This is only reachable
    /// from the [`SocketState::Initial`] state.
    Connecting(TcpStream),
    /// The `connect` syscall has been called on the socket and
    /// we ensured that the connection is established, or
    /// the socket was created by the `accept` syscall.
    /// For a socket created using the `connect` syscall, this is
    /// only reachable from the [`SocketState::Connecting`] state.
    Connected(TcpStream),
    /// The SO_ERROR socket option has been set after calling
    /// the `connect` syscall, indicating that the connection
    /// attempt failed. By the POSIX specification, a socket is
    /// is an unspecified state after a failed connection attempt
    /// and thus nothing (except destroying the socket) should be
    /// supported when a socket is in this state.
    ConnectionFailed(TcpStream),
    /// The socket state machine is transitioning between two states
    /// which contain an underlying host socket. This state is never
    /// observable, it's only needed as a placeholder state to safely
    /// acquire ownership of the underlying host socket.
    // FIXME: This would not be needed with `replace_with`, but sadly
    // this isn't part of the standard library and we don't want to add
    // an extra dependency for this.
    None,
}

impl SocketState {
    /// View the underlying host socket as a [`socket2::SockRef`].
    ///
    /// **Note**: Potentially blocking operations need to be performed on the
    /// underlying [`TcpStream`] and [`TcpListener`] as it would break the mio
    /// poll on Windows hosts when performed directly on the [`socket2::SockRef`].
    fn as_socket_ref<'a>(&'a self) -> socket2::SockRef<'a> {
        match self {
            SocketState::Initial(socket) => socket.into(),
            SocketState::Listening(listener) => listener.into(),
            SocketState::Connecting(stream)
            | SocketState::Connected(stream)
            | SocketState::ConnectionFailed(stream) => stream.into(),
            SocketState::None => unreachable!(),
        }
    }
}

/// Helper struct which stores all TCP keepalive options which are supported
/// by [`socket2::TcpKeepalive`]. Since it's not possible to query the values
/// of a [`socket2::TcpKeepalive`] we need this helper.
#[derive(Debug, Clone, Default)]
struct TcpKeepaliveOptions {
    /// The time after which TCP keepalive probes will be sent on idle connections (in seconds).
    idle_time: Option<u32>,
    /// The time interval between TCP keepalive probes if previous probes got no reply (in seconds).
    retry_interval: Option<u32>,
    /// The maximum number of TCP keepalive probes that will be sent before dropping a connection.
    retries: Option<u32>,
}

impl TcpKeepaliveOptions {
    fn into_socket2<'tcx>(&self) -> InterpResult<'tcx, socket2::TcpKeepalive> {
        let TcpKeepaliveOptions { retries, retry_interval, idle_time } = *self;

        let mut keepalive = socket2::TcpKeepalive::new();
        if let Some(retries) = retries {
            cfg_select! {
                target_os = "solaris" => {
                    let _unused = retries;
                    throw_unsup_format!(
                        "setsockopt: setting TCP keepalive retries is not supported on this host"
                    );
                }
                _ => keepalive = keepalive.with_retries(retries),
            }
        }
        if let Some(interval) = retry_interval {
            cfg_select! {
                target_os = "solaris" => {
                    let _unused = interval;
                    throw_unsup_format!(
                        "setsockopt: setting TCP keepalive interval is not supported on this host"
                    );
                }
                _ => {
                    keepalive = keepalive.with_interval(Duration::from_secs(u64::from(interval)));
                }
            }
        }
        if let Some(time) = idle_time {
            // Unfortunately, `with_time` exists in socket2 even on OSes where it does nothing.
            // We therefore cannot rely on "if it builds, it works" and need to explicitly list
            // supported OSes. All tier 2 "with host tools" OSes should be fine.
            cfg_select! {
                any(
                    target_os = "linux",
                    target_os = "android",
                    target_os = "macos",
                    target_os = "freebsd",
                    target_os = "netbsd",
                    target_os = "illumos",
                    target_os = "solaris",
                    target_os = "windows",
                ) => {
                    keepalive = keepalive.with_time(Duration::from_secs(u64::from(time)));
                }
                _ => {
                    let _unused = time;
                    throw_unsup_format!(
                        "setsockopt: setting TCP keepalive time is not supported on this host"
                    );
                }
            }
        }
        interp_ok(keepalive)
    }
}

#[derive(Debug)]
pub(super) struct TcpSocket {
    /// Family of the socket, used to ensure socket only binds/connects to address of
    /// same family.
    family: socket2::Domain,
    /// Current state of the inner socket.
    state: RefCell<SocketState>,
    /// Whether this fd is non-blocking or not.
    is_non_block: Cell<bool>,
    /// Whether the socket is implicitly or explicitly bound to an address.
    is_bound: Cell<bool>,
    /// The current blocking I/O readiness of the file description.
    io_readiness: RefCell<Readiness>,
    /// [`Some`] when the socket had an async error which has not yet been fetched via `SO_ERROR`.
    error: RefCell<Option<io::Error>>,
    /// Read timeout of the socket. [`None`] means that reads can block indefinitely.
    /// The timeout is applied to the monotonic clock (the Unix specification doesn't
    /// specify which clock to use, but the monotonic clock is more common for
    /// relative timeouts).
    /// This is ignored when the socket is non-blocking.
    read_timeout: Cell<Option<Duration>>,
    /// Write timeout of the socket. [`None`] means that writes can block indefinitely.
    /// The timeout is applied to the monotonic clock (the Unix specification doesn't
    /// specify which clock to use, but the monotonic clock is more common
    /// for relative timeouts).
    /// This is ignored when the socket is non-blocking.
    write_timeout: Cell<Option<Duration>>,
    /// TCP keepalive options of the socket. We need to manually keep track of this
    /// since socket2 doesn't allow querying all TCP keepalive options on Windows hosts,
    /// and since setting only one of the options without altering the
    /// other is not portably supported either.
    // FIXME: This is no longer needed once socket2 v0.6.8 is released.
    // See <https://github.com/rust-lang/socket2/pull/717>.
    keepalive: RefCell<TcpKeepaliveOptions>,
    /// State for being watched by epoll.
    watched: ReadinessWatched,
}

impl TcpSocket {
    pub fn new<'tcx>(
        family: socket2::Domain,
        is_non_block: bool,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> io::Result<FileDescriptionRef<Self>> {
        let socket =
            socket2::Socket::new(family, socket2::Type::STREAM, Some(socket2::Protocol::TCP))?;
        // The underlying host socket needs to be non-blocking. The actual
        // blocking mode of the socket is stored in `is_non_block`.
        socket.set_nonblocking(true)?;

        // We don't add the newly created socket to the blocking I/O manager
        // until we can create a mio TcpStream or TcpListener because
        // `socket2::Socket` doesn't implement `mio::Source`.
        // This is fine since the readiness of a TCP socket (at least under Linux)
        // does have a static initial readiness until `connect` or `listen` is
        // invoked on it.

        let tcp_socket = TcpSocket {
            family,
            state: RefCell::new(SocketState::Initial(socket)),
            is_non_block: Cell::new(is_non_block),
            is_bound: Cell::new(false),
            io_readiness: RefCell::new(INITIAL_TCP_SOCKET_READINESS),
            error: RefCell::new(None),
            read_timeout: Cell::new(None),
            write_timeout: Cell::new(None),
            keepalive: RefCell::default(),
            watched: ReadinessWatched::default(),
        };

        Ok(ecx.machine.fds.new_ref(tcp_socket))
    }
}

impl FileDescription for TcpSocket {
    fn name(&self) -> &'static str {
        "tcp socket"
    }

    fn read<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        ptr: Pointer,
        len: u64,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
    ) -> InterpResult<'tcx> {
        self.recv(
            communicate_allowed,
            ptr,
            len,
            /* is_peek */ false,
            /* is_non_block */ false,
            ecx,
            callback!(
                @capture<'tcx> {
                    finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
                } |ecx, result: Result<(u64, Option<SocketAddr>), IoError>| {
                    finish.call(ecx, result.map(|(bytes, _)| bytes))
                }
            ),
        )
    }

    fn write<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        ptr: Pointer,
        len: u64,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
    ) -> InterpResult<'tcx> {
        self.send(
            communicate_allowed,
            ptr,
            len,
            /* is_non_block */ false,
            /* dest_addr */ None,
            ecx,
            finish,
        )
    }

    fn short_fd_operations(&self) -> bool {
        // Linux guarantees that when a read/write on a streaming socket comes back short,
        // the kernel buffer is empty/full:
        // See <https://man7.org/linux/man-pages/man7/epoll.7.html> in Q&A section.
        // So we can't do short reads/writes here.
        false
    }

    fn as_unix(self: FileDescriptionRef<Self>) -> FileDescriptionRef<dyn UnixFileDescription> {
        self
    }

    fn readiness_watched(&self) -> Option<&ReadinessWatched> {
        Some(&self.watched)
    }

    fn readiness<'tcx>(&self, _tcx: TyCtxt<'tcx>) -> Readiness {
        *self.io_readiness.borrow()
    }
}

impl UnixFileDescription for TcpSocket {
    fn get_flags<'tcx>(&self, ecx: &mut MiriInterpCx<'tcx>) -> InterpResult<'tcx, Scalar> {
        let mut flags = ecx.eval_libc_i32("O_RDWR");

        if self.is_non_block.get() {
            flags |= ecx.eval_libc_i32("O_NONBLOCK");
        }

        interp_ok(Scalar::from_i32(flags))
    }

    fn set_flags<'tcx>(
        &self,
        flags: i32,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Scalar> {
        let mut flags = Flags(flags);

        // O_NONBLOCK flag can be set / unset by user.
        self.is_non_block.set(flags.take(ecx.eval_libc_i32("O_NONBLOCK")));

        // Throw error if there is any unsupported flag.
        flags.check_empty("`fcntl` on a TCP socket")?;

        interp_ok(Scalar::from_i32(0))
    }

    fn as_socket(
        self: FileDescriptionRef<Self>,
    ) -> Option<FileDescriptionRef<dyn UnixSocketFileDescription>> {
        Some(self)
    }
}

impl UnixSocketFileDescription for TcpSocket {
    fn bind<'tcx>(
        self: FileDescriptionRef<TcpSocket>,
        communicate_allowed: bool,
        address: SocketAddr,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");
        ecx.ensure_not_failed(&self, "bind")?;

        let address_family = match &address {
            SocketAddr::V4(_) => socket2::Domain::IPV4,
            SocketAddr::V6(_) => socket2::Domain::IPV6,
        };

        if self.family != address_family {
            // Attempted to bind an address from a family that doesn't match
            // the family of the socket.
            let err = if matches!(ecx.tcx.sess.target.os, Os::Linux | Os::Android) {
                // Linux man page states that `EINVAL` is used when there is an address family mismatch.
                // See <https://man7.org/linux/man-pages/man2/bind.2.html>
                LibcError("EINVAL")
            } else {
                // POSIX man page states that `EAFNOSUPPORT` should be used when there is an address
                // family mismatch.
                // See <https://man7.org/linux/man-pages/man3/bind.3p.html>
                LibcError("EAFNOSUPPORT")
            };
            return interp_ok(Err(err));
        }

        let state = self.state.borrow();
        let socket = state.as_socket_ref();

        // `bind` is a non-blocking operation for TCP sockets.
        if let Err(e) = socket.bind(&socket2::SockAddr::from(address)) {
            return interp_ok(Err(IoError::HostError(e)));
        }

        // The socket has been explicitly bound to a local address.
        self.is_bound.set(true);

        interp_ok(Ok(()))
    }

    fn listen<'tcx>(
        self: FileDescriptionRef<TcpSocket>,
        communicate_allowed: bool,
        backlog: i32,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");
        ecx.ensure_not_failed(&self, "listen")?;

        let mut state = self.state.borrow_mut();

        // We'll only attempt to invoke `listen` on the socket if it's not already
        // connected because POSIX specifies that EINVAL should be returned in this
        // case.
        let socket = match &*state {
            SocketState::Initial(_) | SocketState::Listening(_) => state.as_socket_ref(),
            // POSIX states that connected sockets cannot start listening,
            // so we can return early here to simplify the remaining shim.
            SocketState::Connecting(_) | SocketState::Connected(_) =>
                return interp_ok(Err(LibcError("EINVAL"))),
            SocketState::ConnectionFailed(_) | SocketState::None => unreachable!(),
        };

        // Despite not being specified by POSIX, on most of our supported Unix-like platforms
        // (confirmed on Linux, macOS, FreeBSD, and Solaris) TCP sockets get implicitly bound
        // to the unspecified address at a random port when `listen` is invoked on an unbound
        // socket. Thus, Miri models the same non-POSIX behavior and treats a socket as bound
        // once `listen` has successfully been invoked on an unbound socket.

        if cfg!(windows) && !self.is_bound.get() {
            // Implicitly binding a TCP socket by invoking `listen` on an
            // unbound socket causes EINVAL on Windows hosts. We thus
            // explicitly bind the socket to an unspecified address with
            // a random port before listening.
            //
            // When the subsequent `listen` fails we behave incorrectly
            // because a previously unbound socket is now bound. However,
            // since `listen` can only fail for system resource errors
            // (e.g., ENOBUFS) this isn't a problem in reality.

            let address = if self.family == socket2::Domain::IPV4 {
                SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, /* port */ 0))
            } else {
                SocketAddr::V6(SocketAddrV6::new(
                    Ipv6Addr::UNSPECIFIED,
                    /* port */ 0,
                    /* flowinfo */ 0,
                    /* scope_id */ 0,
                ))
            };

            if let Err(e) = socket.bind(&socket2::SockAddr::from(address)) {
                return interp_ok(Err(IoError::HostError(e)));
            }

            // We just explicitly bound the socket to a local address.
            self.is_bound.set(true);
        }

        if let Err(e) = socket.listen(backlog) {
            return interp_ok(Err(IoError::HostError(e)));
        }

        // As mentioned above, we treat listening sockets as implicitly bound to a
        // local address if they weren't already bound before the `listen` invocation.
        self.is_bound.set(true);

        if let SocketState::Listening(_) = &*state {
            // The socket was already listening; we just changed the backlog.
            // The socket is already registered to the blocking I/O manager
            // and we also don't need to perform a state transition.
            return interp_ok(Ok(()));
        }

        // Temporarily use dummy state to take ownership of the underlying socket.
        let SocketState::Initial(socket) = mem::replace(&mut *state, SocketState::None) else {
            unreachable!()
        };

        let listener = cfg_select! {
            // Turn the `socket2::Socket` into a `mio::TcpListener`.
            // We follow Tokio's TCP socket implementation:
            // See <https://github.com/tokio-rs/tokio/blob/2120bee/tokio/src/net/tcp/socket.rs#L906-L925>
            unix => {{
                use std::os::fd::OwnedFd;
                TcpListener::from(OwnedFd::from(socket))
            }},
            windows => {{
                use std::os::windows::io::OwnedSocket;
                TcpListener::from(OwnedSocket::from(socket))
            }},
            _ => unreachable!("unsupported host platform"),
        };

        *state = SocketState::Listening(listener);
        drop(state);

        // Clear the "artificial" readiness as we are about to put the blocking
        // I/O manager in charge of handling readiness.
        self.io_readiness.replace(Readiness::EMPTY);
        ecx.update_fd_readiness(self.clone(), ReadinessUpdateFlags::DEFAULT)?;

        // Register the socket to the blocking I/O manager. Can only happen
        // now that we have created a mio TcpListener.
        ecx.machine.blocking_io.register(self);

        interp_ok(Ok(()))
    }

    fn accept<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        flags: i32,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<(FdNum, SocketAddr), IoError>>,
    ) -> InterpResult<'tcx> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");

        if !matches!(*self.state.borrow(), SocketState::Listening(_)) {
            throw_unsup_format!(
                "accept: accepting incoming connections is only allowed when tcp socket is listening"
            )
        };

        if self.is_non_block.get() {
            // We have a non-blocking socket and thus don't want to block until
            // we can accept an incoming connection.
            let result = ecx.try_non_block_accept(&self, flags)?;
            finish.call(ecx, result)
        } else {
            // The socket is in blocking mode and thus the accept call should block
            // until an incoming connection is ready.

            if self.read_timeout.get().is_some() {
                // Some Unixes like Linux also apply the SO_RCVTIMEO socket option
                // to `accept` calls:
                // <https://github.com/torvalds/linux/blob/HEAD/net/ipv4/inet_connection_sock.c#L668-L675>
                // This is currently not supported by Miri.
                throw_unsup_format!(
                    "accept: blocking tcp accept is not supported when SO_RCVTIMEO is non-zero"
                )
            }

            ecx.block_for_accept(self, flags, finish)
        }
    }

    fn connect<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        address: SocketAddr,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<(), IoError>>,
    ) -> InterpResult<'tcx> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");
        ecx.ensure_not_failed(&self, "connect")?;

        let mut state = self.state.borrow_mut();

        // We'll only attempt to invoke `connect` on the socket if it's not already
        // connected or listening because POSIX specifies error codes which should
        // be returned in those cases.
        let socket = match &*state {
            SocketState::Initial(socket) => socket,
            SocketState::Listening(_) => {
                let err = if matches!(ecx.tcx.sess.target.os, Os::Linux | Os::Android) {
                    // Linux-like targets return EISCONN when attempting to invoke
                    // `connect` on an already listening socket.
                    // See <https://man7.org/linux/man-pages/man2/connect.2.html>
                    LibcError("EISCONN")
                } else {
                    // POSIX specifies to return EOPNOTSUPP when attempting to invoke
                    // `connect` on an already listening socket.
                    // See <https://man7.org/linux/man-pages/man3/connect.3p.html>
                    LibcError("EOPNOTSUPP")
                };
                return finish.call(ecx, Err(err));
            }
            // The socket is already connected.
            // Subsequent connection attempts return EISCONN for TCP sockets.
            SocketState::Connected(_) => return finish.call(ecx, Err(LibcError("EISCONN"))),
            // The socket is already in a connecting state.
            // Subsequent connection attempts return EALREADY for TCP sockets.
            SocketState::Connecting(_) => return finish.call(ecx, Err(LibcError("EALREADY"))),
            SocketState::ConnectionFailed(_) | SocketState::None => unreachable!(),
        };

        let result = socket.connect(&socket2::SockAddr::from(address));

        // Boolean whether the connection attempt "failed" because it could not be
        // completed immediately without blocking.
        let is_in_progress = result.as_ref().is_err_and(|e| {
            // On Windows hosts non-blocking connects fail with EWOULDBLOCK when the connection cannot
            // be established immediately, while on Unix-like hosts they fail with EINPROGRESS.
            matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::InProgress)
        });

        if !is_in_progress && let Err(e) = result {
            // There was a "real" error during connection establishment.
            return finish.call(ecx, Err(IoError::HostError(e)));
        }

        // Temporarily use dummy state to take ownership of the underlying socket.
        let SocketState::Initial(socket) = mem::replace(&mut *state, SocketState::None) else {
            unreachable!()
        };

        let stream = cfg_select! {
            // Turn the `socket2::Socket` into a `mio::TcpStream`.
            // We follow Tokio's TCP socket implementation:
            // See <https://github.com/tokio-rs/tokio/blob/2120bee/tokio/src/net/tcp/socket.rs#L841-L869>
            unix => {{
                use std::os::fd::OwnedFd;
                TcpStream::from(OwnedFd::from(socket))
            }},
            windows => {{
                use std::os::windows::io::OwnedSocket;
                TcpStream::from(OwnedSocket::from(socket))
            }},
            _ => unreachable!("unsupported host platform"),
        };

        *state = SocketState::Connecting(stream);
        drop(state);

        // Connecting sockets are implicitly bound to a local address.
        self.is_bound.set(true);

        // Clear the "artificial" readiness as we are about to put the blocking
        // I/O manager in charge of handling readiness.
        self.io_readiness.replace(Readiness::EMPTY);
        ecx.update_fd_readiness(self.clone(), ReadinessUpdateFlags::DEFAULT)?;

        // Register the socket to the blocking I/O manager. Can only happen
        // now that we have created a mio TcpStream.
        ecx.machine.blocking_io.register(self.clone());

        if self.is_non_block.get() {
            // We have a non-blocking socket and thus don't want to block until
            // the connection is established.

            if is_in_progress {
                finish.call(ecx, Err(LibcError("EINPROGRESS")))
            } else {
                finish.call(ecx, Ok(()))
            }
        } else {
            // The socket is in blocking mode and thus the connect call should block
            // until the connection with the server is established. A potential
            // EWOULDBLOCK or EINPROGRESS error code is ignored as we emulate a
            // blocking socket.

            if self.write_timeout.get().is_some() {
                // Some Unixes like Linux also apply the SO_SNDTIMEO socket option
                // to `connect` calls:
                // <https://github.com/torvalds/linux/blob/HEAD/net/ipv4/af_inet.c#L701-L710>
                // This is currently not supported by Miri.
                throw_unsup_format!(
                    "connect: blocking connect is not supported when SO_SNDTIMEO is non-zero"
                )
            }

            let socket = self;
            ecx.ensure_connected(
                socket.clone(),
                /* deadline */ None,
                "connect",
                callback!(
                    @capture<'tcx> {
                        socket: FileDescriptionRef<TcpSocket>,
                        finish: DynMachineCallback<'tcx, Result<(), IoError>>,
                    } |ecx, result: Result<(), ()>| {
                        if result.is_err() {
                            // An error occurred whilst connecting. We know
                            // that it has been consumed by `ensure_connected`
                            // and is now stored in `socket.error`.
                            let err = socket.error.take().unwrap();
                            finish.call(ecx, Err(IoError::HostError(err)))
                        } else {
                            finish.call(ecx, Ok(()))
                        }
                    }
                ),
            )
        }
    }

    fn send<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        ptr: Pointer,
        len: u64,
        is_non_block: bool,
        // For stream-based sockets `send` and `sendto` are equivalent and
        // we can thus ignore the destination address.
        _dest_addr: Option<SocketAddr>,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
    ) -> InterpResult<'tcx> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");

        let is_non_block = is_non_block || self.is_non_block.get();
        let deadline = socket_action_deadline(ecx, is_non_block, self.write_timeout.get());

        let socket = self;
        ecx.ensure_connected(
            socket.clone(),
            deadline.clone(),
            "send",
            callback!(
                @capture<'tcx> {
                    socket: FileDescriptionRef<TcpSocket>,
                    deadline: Option<Deadline>,
                    ptr: Pointer,
                    len: u64,
                    is_non_block: bool,
                    finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
                } |ecx, result: Result<(), ()>| {
                    if result.is_err() {
                        return finish.call(ecx, Err(LibcError("ENOTCONN")))
                    }

                    if is_non_block {
                        // We have a non-blocking operation or a non-blocking socket and
                        // thus don't want to block until we can send.
                        let result = ecx.try_non_block_send(&socket, ptr, len)?;
                        finish.call(ecx, result)
                    } else {
                        // The socket is in blocking mode and thus the send call should block
                        // until we can send some bytes into the socket or the timeout exceeded.
                        ecx.block_for_send(socket, deadline, ptr, len, finish)
                    }
                }
            ),
        )
    }

    fn recv<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        ptr: Pointer,
        len: u64,
        is_peek: bool,
        is_non_block: bool,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<(u64, Option<SocketAddr>), IoError>>,
    ) -> InterpResult<'tcx> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");

        let is_non_block = is_non_block || self.is_non_block.get();
        let deadline = socket_action_deadline(ecx, is_non_block, self.read_timeout.get());

        let socket = self;
        ecx.ensure_connected(
            socket.clone(),
            deadline.clone(),
            "recv",
            callback!(
                @capture<'tcx> {
                    socket: FileDescriptionRef<TcpSocket>,
                    deadline: Option<Deadline>,
                    ptr: Pointer,
                    len: u64,
                    is_peek: bool,
                    is_non_block: bool,
                    finish: DynMachineCallback<'tcx, Result<(u64, Option<SocketAddr>), IoError>>,
                } |ecx, result: Result<(), ()>| {
                    if result.is_err() {
                        return finish.call(ecx, Err(LibcError("ENOTCONN")))
                    }

                    if is_non_block {
                        // We have a non-blocking operation or a non-blocking socket and
                        // thus don't want to block until we can receive.
                        let result = ecx.try_non_block_recv(&socket, ptr, len, is_peek)?;
                        finish.call(ecx, result.map(|bytes| (bytes, /* source_addr */ None)))
                    } else {
                        // The socket is in blocking mode and thus the receive call should block
                        // until we can receive some bytes from the socket or the timeout exceeded.
                        ecx.block_for_recv(socket, deadline, ptr, len, is_peek, callback!(
                            @capture<'tcx> {
                                finish: DynMachineCallback<'tcx, Result<(u64, Option<SocketAddr>), IoError>>,
                            } |ecx, result: Result<u64, IoError>| {
                                // The source address of the data isn't available for stream-based sockets.
                                finish.call(ecx, result.map(|bytes| (bytes, /* source_addr */ None)))
                            }
                        ))
                    }
                }
            ),
        )
    }

    fn setsockopt<'tcx>(
        self: FileDescriptionRef<Self>,
        level: i32,
        option: i32,
        value_ptr: Pointer,
        value_len: u64,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        if level == ecx.eval_libc_i32("SOL_SOCKET") {
            return ecx.set_generic_socket_option(option, value_ptr, value_len, self);
        } else if level == ecx.eval_libc_i32("IPPROTO_IP") {
            return ecx.set_ipv4_socket_option(
                option,
                value_ptr,
                value_len,
                self.state.borrow().as_socket_ref(),
            );
        } else if level == ecx.eval_libc_i32("IPPROTO_IPV6") {
            return ecx.set_ipv6_socket_option(
                option,
                value_ptr,
                value_len,
                self.state.borrow().as_socket_ref(),
                /* supports_multicast */ false,
            );
        } else if level == ecx.eval_libc_i32("IPPROTO_TCP") {
            return ecx.set_tcp_socket_option(
                option,
                value_ptr,
                value_len,
                self.state.borrow().as_socket_ref(),
                &self.keepalive,
            );
        }

        throw_unsup_format!(
            "setsockopt: level {level:#x} is unsupported, only SOL_SOCKET, IPPROTO_IP, \
           IPPROTO_IPV6 and IPPROTO_TCP are allowed"
        );
    }

    fn getsockopt<'tcx>(
        self: FileDescriptionRef<Self>,
        level: i32,
        option: i32,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<MPlaceTy<'tcx>, IoError>> {
        if level == ecx.eval_libc_i32("SOL_SOCKET") {
            ecx.get_generic_socket_option(option, self)
        } else if level == ecx.eval_libc_i32("IPPROTO_IP") {
            ecx.get_ipv4_socket_option(option, self.state.borrow().as_socket_ref())
        } else if level == ecx.eval_libc_i32("IPPROTO_IPV6") {
            ecx.get_ipv6_socket_option(
                option,
                self.state.borrow().as_socket_ref(),
                /* supports_multicast */ false,
            )
        } else if level == ecx.eval_libc_i32("IPPROTO_TCP") {
            ecx.get_tcp_socket_option(option, self.state.borrow().as_socket_ref(), &self.keepalive)
        } else {
            throw_unsup_format!(
                "getsockopt: level {level:#x} is unsupported, only SOL_SOCKET, IPPROTO_IP, \
               IPPROTO_IPV6 and IPPROTO_TCP are allowed"
            )
        }
    }

    fn getsockname<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<SocketAddr, IoError>> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");
        ecx.ensure_not_failed(&self, "getsockname")?;

        if !self.is_bound.get() {
            // Since Windows returns EINVAL when invoking `getsockname` on
            // a socket which hasn't been bound yet, we need to manually
            // return an unspecified address here.

            let address = if self.family == socket2::Domain::IPV4 {
                SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, /* port */ 0))
            } else {
                SocketAddr::V6(SocketAddrV6::new(
                    Ipv6Addr::UNSPECIFIED,
                    /* port */ 0,
                    /* flowinfo */ 0,
                    /* scope_id */ 0,
                ))
            };
            return interp_ok(Ok(address));
        }

        let state = self.state.borrow();
        let socket = state.as_socket_ref();

        if cfg!(windows)
            && let SocketState::Connecting(_) = &*state
        {
            // FIXME: On Windows hosts `getsockname` returns `0.0.0.0:0` whilst the socket is connecting:
            // <https://learn.microsoft.com/en-us/windows/win32/api/winsock/nf-winsock-getsockname#remarks>
            // This is problematic because UNIX targets could expect a real local address even
            // for a connecting non-blocking socket.

            static DEDUP: atomic::AtomicBool = atomic::AtomicBool::new(false);
            if !DEDUP.swap(true, atomic::Ordering::Relaxed) {
                ecx.emit_diagnostic(NonHaltingDiagnostic::ConnectingSocketGetsockname);
            }
        }

        match socket.local_addr() {
            Ok(address) => interp_ok(Ok(address.as_socket().unwrap())),
            Err(e) => interp_ok(Err(IoError::HostError(e))),
        }
    }

    fn getpeername<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        ecx: &mut MiriInterpCx<'tcx>,
        finish: DynMachineCallback<'tcx, Result<SocketAddr, IoError>>,
    ) -> InterpResult<'tcx> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");

        let socket = self;
        // It's only safe to call [`TcpStream::peer_addr`] after the socket is connected since
        // UNIX targets should return ENOTCONN when the connection is not yet established.
        ecx.ensure_connected(
            socket.clone(),
            // Check whether the socket is connected without blocking.
            Some(ecx.machine.monotonic_clock.now().into()),
            "getpeername",
            callback!(
                @capture<'tcx> {
                    socket: FileDescriptionRef<TcpSocket>,
                    finish: DynMachineCallback<'tcx, Result<SocketAddr, IoError>>,
                } |ecx, result: Result<(), ()>| {
                    if result.is_err() {
                        return finish.call(ecx, Err(LibcError("ENOTCONN")))
                    };

                    let SocketState::Connected(stream) = &*socket.state.borrow() else {
                        unreachable!()
                    };

                    let result = stream.peer_addr().map_err(IoError::HostError);
                    finish.call(ecx, result)
                }
            ),
        )
    }

    fn shutdown<'tcx>(
        self: FileDescriptionRef<Self>,
        communicate_allowed: bool,
        how: Shutdown,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        assert!(communicate_allowed, "cannot have `TcpSocket` with isolation enabled!");
        ecx.ensure_not_failed(&self, "shutdown")?;

        let state = self.state.borrow();

        let (SocketState::Connecting(stream) | SocketState::Connected(stream)) = &*state else {
            return interp_ok(Err(LibcError("ENOTCONN")));
        };

        if let Err(e) = stream.shutdown(how) {
            return interp_ok(Err(IoError::HostError(e)));
        };

        drop(state);

        // Because we map cross platform mio readiness to our readiness struct and
        // the different platforms don't treat `shutdown` the same way, we set
        // the readiness after a `shutdown` manually to achieve a more consistent
        // readiness. Otherwise we do not generate enough readiness events
        // on partial shutdowns on Windows hosts.
        let mut readiness = self.io_readiness.borrow_mut();
        // Closing the read end of a socket causes an (E)POLLRDHUP event.
        readiness.read_closed |= matches!(how, Shutdown::Read | Shutdown::Both);
        // Only shutting down the write end doesn't cause an (E)POLLHUP event
        // and thus we won't set the `write_closed` readiness for it here.
        readiness.write_closed |= matches!(how, Shutdown::Both);
        // The Linux kernel also sets EPOLLIN when the read end of a socket is closed:
        // <https://github.com/torvalds/linux/blob/HEAD/net/ipv4/tcp.c#L584-L588>
        readiness.readable |= matches!(how, Shutdown::Read | Shutdown::Both);

        drop(readiness);

        // Update the readiness for the socket.
        ecx.update_fd_readiness(self, ReadinessUpdateFlags::DEFAULT)?;

        interp_ok(Ok(()))
    }

    fn set_read_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
        timeout: Option<Duration>,
    ) -> InterpResult<'tcx> {
        self.read_timeout.set(timeout);
        interp_ok(())
    }

    fn get_read_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
    ) -> InterpResult<'tcx, Option<Duration>> {
        interp_ok(self.read_timeout.get())
    }

    fn set_write_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
        timeout: Option<Duration>,
    ) -> InterpResult<'tcx> {
        self.write_timeout.set(timeout);
        interp_ok(())
    }

    fn get_write_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
    ) -> InterpResult<'tcx, Option<Duration>> {
        interp_ok(self.write_timeout.get())
    }

    fn take_error<'tcx>(
        self: FileDescriptionRef<Self>,
        ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Option<io::Error>> {
        // Reading SO_ERROR should always return the latest async error. Because our stored
        // `socket.error` could be outdated, we attempt to update it here.
        ecx.update_last_error(&self);

        // We consume the error. `self.error` is now guaranteed to be `None`.
        let err = self.error.take();

        // We know there is no longer an async error and thus we need to update the
        // I/O and fd readiness of the socket.
        self.io_readiness.borrow_mut().error = false;
        ecx.update_fd_readiness(self, ReadinessUpdateFlags::DEFAULT)?;

        interp_ok(err)
    }

    fn with_socket_ref<T>(&self, cb: impl FnOnce(socket2::SockRef<'_>) -> T) -> Result<T, ()>
    where
        Self: Sized,
    {
        Ok(cb(self.state.borrow().as_socket_ref()))
    }
}

impl<'tcx> EvalContextPrivExt<'tcx> for crate::MiriInterpCx<'tcx> {}
trait EvalContextPrivExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    /// Block the thread until there's an incoming connection or an error occurred.
    /// After a successful accept, `finish` is called with a tuple containing the
    /// file descriptor of the peer socket and it's address.
    ///
    /// This recursively calls itself should the operation still block for some reason.
    ///
    /// **Note**: This function is only safe to call when having previously ensured
    /// that the socket is in [`SocketState::Listening`].
    fn block_for_accept(
        &mut self,
        socket: FileDescriptionRef<TcpSocket>,
        flags: i32,
        finish: DynMachineCallback<'tcx, Result<(FdNum, SocketAddr), IoError>>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        // Since the callback holds a strong reference to the socket, the file description
        // won't be closed as long as some thread is blocked on it. While this reflects
        // what Linux does, for other Unix systems this might differ from the native behavior.
        ecx.block_thread_for_io(
            socket.clone(),
            BlockingIoInterest::Read,
            /* deadline */ None,
            callback!(@capture<'tcx> {
                socket: FileDescriptionRef<TcpSocket>,
                flags: i32,
                finish: DynMachineCallback<'tcx, Result<(FdNum, SocketAddr), IoError>>,
            } |ecx, kind: UnblockKind| {
                // Remove the blocking I/O interest for unblocking this thread.
                ecx.machine.blocking_io.remove_blocked_thread(socket.id(), ecx.machine.threads.active_thread());

                match kind {
                    UnblockKind::Ready => { /* fall-through to below */ },
                    // When the read timeout is exceeded EAGAIN/EWOULDBLOCK is returned.
                    UnblockKind::TimedOut => return finish.call(ecx, Err(LibcError("EWOULDBLOCK")))
                }

                match ecx.try_non_block_accept(&socket, flags)? {
                    Ok((sockfd, addr)) => finish.call(ecx, Ok((sockfd, addr))),
                    Err(IoError::HostError(e)) if e.kind() == io::ErrorKind::WouldBlock => {
                        // We need to block the thread again as it would still block.
                        ecx.block_for_accept(socket, flags, finish)
                    }
                    Err(e) => finish.call(ecx, Err(e)),
                }
            }),
        )
    }

    /// Attempt to accept an incoming connection on the listening socket in a
    /// non-blocking manner. After a successful accept, a tuple containing the
    /// file descriptor of the peer socket and it's address is returned.
    ///
    /// **Note**: This function is only safe to call when having previously ensured
    /// that the socket is in [`SocketState::Listening`].
    fn try_non_block_accept(
        &mut self,
        socket: &FileDescriptionRef<TcpSocket>,
        flags: i32,
    ) -> InterpResult<'tcx, Result<(FdNum, SocketAddr), IoError>> {
        let ecx = self.eval_context_mut();

        let state = socket.state.borrow();
        let SocketState::Listening(listener) = &*state else {
            panic!(
                "try_non_block_accept must only be called when socket is in `SocketState::Listening`"
            )
        };

        let (stream, addr) = match listener.accept() {
            Ok(peer) => peer,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                // We know that the source is not readable so we need to update its readiness.
                socket.io_readiness.borrow_mut().readable = false;
                ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::DEFAULT)?;

                return interp_ok(Err(IoError::HostError(e)));
            }
            Err(e) => return interp_ok(Err(IoError::HostError(e))),
        };

        // Interpret the flags.
        let mut is_client_sock_nonblock = false;
        let mut is_cloexec = false;
        let mut flags = Flags(flags);
        if matches!(
            ecx.tcx.sess.target.os,
            Os::Linux | Os::Android | Os::FreeBsd | Os::Solaris | Os::Illumos
        ) {
            // SOCK_NONBLOCK and SOCK_CLOEXEC only exist on Linux, Android, FreeBSD,
            // Solaris, and Illumos targets.
            is_client_sock_nonblock = flags.take(ecx.eval_libc_i32("SOCK_NONBLOCK"));
            is_cloexec = flags.take(ecx.eval_libc_i32("SOCK_CLOEXEC"));
        }
        flags.check_empty("`accept4`")?;

        let family = match addr {
            SocketAddr::V4(_) => socket2::Domain::IPV4,
            SocketAddr::V6(_) => socket2::Domain::IPV6,
        };

        let fd = ecx.machine.fds.new_ref(TcpSocket {
            family,
            state: RefCell::new(SocketState::Connected(stream)),
            is_non_block: Cell::new(is_client_sock_nonblock),
            // Connected sockets are implicitly bound to a local address.
            is_bound: Cell::new(true),
            io_readiness: RefCell::new(Readiness::EMPTY),
            error: RefCell::new(None),
            read_timeout: Cell::new(None),
            write_timeout: Cell::new(None),
            keepalive: RefCell::default(),
            watched: ReadinessWatched::default(),
        });
        // Register the socket to the blocking I/O manager because
        // there is an associated host socket.
        ecx.machine.blocking_io.register(fd.clone());
        let Some(sockfd) = ecx.machine.fds.insert(fd, FileDescriptorFlags { is_cloexec }) else {
            return interp_ok(Err(LibcError("EMFILE")));
        };
        interp_ok(Ok((sockfd, addr)))
    }

    /// Block the thread until we can send bytes into the connected socket
    /// or an error occurred.
    ///
    /// This recursively calls itself should the operation still block for some reason.
    ///
    /// **Note**: This function is only safe to call when having previously ensured
    /// that the socket is in [`SocketState::Connected`].
    fn block_for_send(
        &mut self,
        socket: FileDescriptionRef<TcpSocket>,
        deadline: Option<Deadline>,
        buffer_ptr: Pointer,
        length: u64,
        finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        // Since the callback holds a strong reference to the socket, the file description
        // won't be closed as long as some thread is blocked on it. While this reflects
        // what Linux does, for other Unix systems this might differ from the native behavior.
        ecx.block_thread_for_io(
            socket.clone(),
            BlockingIoInterest::Write,
            deadline.clone(),
            callback!(@capture<'tcx> {
                socket: FileDescriptionRef<TcpSocket>,
                deadline: Option<Deadline>,
                buffer_ptr: Pointer,
                length: u64,
                finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
            } |ecx, kind: UnblockKind| {
                // Remove the blocking I/O interest for unblocking this thread.
                ecx.machine.blocking_io.remove_blocked_thread(socket.id(), ecx.machine.threads.active_thread());

                match kind {
                    UnblockKind::Ready => { /* fall-through to below */ },
                    // When the write timeout is exceeded EAGAIN/EWOULDBLOCK is returned.
                    UnblockKind::TimedOut => return finish.call(ecx, Err(LibcError("EWOULDBLOCK")))
                }

                match ecx.try_non_block_send(&socket, buffer_ptr, length)? {
                    Err(IoError::HostError(e)) if e.kind() == io::ErrorKind::WouldBlock => {
                        // We need to block the thread again as it would still block.
                        ecx.block_for_send(socket, deadline, buffer_ptr, length, finish)
                    },
                    result => finish.call(ecx, result)
                }
            }),
        )
    }

    /// Attempt to send bytes into the connected socket in a non-blocking manner.
    ///
    /// **Note**: This function is only safe to call when having previously ensured
    /// that the socket is in [`SocketState::Connected`].
    fn try_non_block_send(
        &mut self,
        socket: &FileDescriptionRef<TcpSocket>,
        buffer_ptr: Pointer,
        length: u64,
    ) -> InterpResult<'tcx, Result<u64, IoError>> {
        let ecx = self.eval_context_mut();

        let mut state = socket.state.borrow_mut();
        let SocketState::Connected(stream) = &mut *state else {
            panic!("try_non_block_send must only be called when the socket is connected")
        };

        // This is a *non-blocking* write.
        let result = ecx.write_to_host(buffer_ptr, length, |buf| stream.write(buf))?;

        drop(state);

        // A write should never succeed when the `write_closed` readiness is set for this socket.
        if result.is_ok() {
            assert!(!socket.io_readiness.borrow().write_closed, "successful write after close");
        }

        match result {
            Err(IoError::HostError(e))
                if matches!(e.kind(), io::ErrorKind::NotConnected | io::ErrorKind::WouldBlock) =>
            {
                // We know that the source is not writable so we need to update its readiness.
                socket.io_readiness.borrow_mut().writable = false;
                ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::DEFAULT)?;

                // On Windows hosts, `send` can return WSAENOTCONN where EAGAIN or EWOULDBLOCK
                // would be returned on UNIX-like systems. We thus remap this error to an EWOULDBLOCK.
                interp_ok(Err(IoError::HostError(io::ErrorKind::WouldBlock.into())))
            }
            Ok(bytes_written) if bytes_written < length => {
                // We had a short write. On Unix hosts using the `epoll` and `kqueue` backends, a
                // short write means that the write buffer is full. We update the readiness
                // accordingly, which means that next time we see "writable" we will report an
                // edge. Some applications (e.g. tokio) rely on this behavior; see
                // <https://github.com/tokio-rs/tokio/blob/HEAD/tokio/src/io/poll_evented.rs#L244-L264>.
                if cfg!(any(
                    // epoll
                    target_os = "android",
                    target_os = "illumos",
                    target_os = "linux",
                    target_os = "redox",
                    // kqueue
                    target_os = "dragonfly",
                    target_os = "freebsd",
                    target_os = "ios",
                    target_os = "macos",
                    target_os = "netbsd",
                    target_os = "openbsd",
                    target_os = "tvos",
                    target_os = "visionos",
                    target_os = "watchos",
                )) {
                    socket.io_readiness.borrow_mut().writable = false;
                    ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::DEFAULT)?;
                } else {
                    // On hosts which don't use the `epoll` or `kqueue` backends, a short write
                    // doesn't imply a full write buffer. However, the target we are emulating might
                    // guarantee this behavior. To prevent applications from being stuck on such
                    // targets waiting on a new readiness event, we emit a new edge which still
                    // contains a writable readiness. This should trick the applications into trying
                    // another write which would then return EWOULDBLOCK should it really be full.
                    // This results in an unrealistic execution but we don't have another way of
                    // finding out whether the write buffer is full. The "default case" of linux
                    // host and linux target isn't affected by this.
                    ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::FORCE_EDGE)?;
                }
                interp_ok(result)
            }
            result => interp_ok(result),
        }
    }

    /// Block the thread until we can receive bytes from the connected socket
    /// or an error occurred.
    ///
    /// This recursively calls itself should the operation still block for some reason.
    ///
    /// **Note**: This function is only safe to call when having previously ensured
    /// that the socket is in [`SocketState::Connected`].
    fn block_for_recv(
        &mut self,
        socket: FileDescriptionRef<TcpSocket>,
        deadline: Option<Deadline>,
        buffer_ptr: Pointer,
        length: u64,
        should_peek: bool,
        finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();
        // Since the callback holds a strong reference to the socket, the file description
        // won't be closed as long as some thread is blocked on it. While this reflects
        // what Linux does, for other Unix systems this might differ from the native behavior.
        ecx.block_thread_for_io(
            socket.clone(),
            BlockingIoInterest::Read,
            deadline.clone(),
            callback!(@capture<'tcx> {
                socket: FileDescriptionRef<TcpSocket>,
                deadline: Option<Deadline>,
                buffer_ptr: Pointer,
                length: u64,
                should_peek: bool,
                finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
            } |ecx, kind: UnblockKind| {
                // Remove the blocking I/O interest for unblocking this thread.
                ecx.machine.blocking_io.remove_blocked_thread(socket.id(), ecx.machine.threads.active_thread());

                match kind {
                    UnblockKind::Ready => { /* fall-through to below */ },
                    // When the read timeout is exceeded EAGAIN/EWOULDBLOCK is returned.
                    UnblockKind::TimedOut => return finish.call(ecx, Err(LibcError("EWOULDBLOCK")))
                }

                match ecx.try_non_block_recv(&socket, buffer_ptr, length, should_peek)? {
                    Err(IoError::HostError(e)) if e.kind() == io::ErrorKind::WouldBlock => {
                        // We need to block the thread again as it would still block.
                        ecx.block_for_recv(socket, deadline, buffer_ptr, length, should_peek, finish)
                    },
                    result => finish.call(ecx, result)
                }
            }),
        )
    }

    /// Attempt to receive bytes from the connected socket in a non-blocking manner.
    ///
    /// **Note**: This function is only safe to call when having previously ensured
    /// that the socket is in [`SocketState::Connected`].
    fn try_non_block_recv(
        &mut self,
        socket: &FileDescriptionRef<TcpSocket>,
        buffer_ptr: Pointer,
        length: u64,
        should_peek: bool,
    ) -> InterpResult<'tcx, Result<u64, IoError>> {
        let ecx = self.eval_context_mut();

        let mut state = socket.state.borrow_mut();
        let SocketState::Connected(stream) = &mut *state else {
            panic!("try_non_block_recv must only be called when the socket is connected")
        };

        // This is a *non-blocking* read/peek.
        let result = ecx.read_from_host(buffer_ptr, length, |buf| {
            if should_peek { stream.peek(buf) } else { stream.read(buf) }
        })?;

        drop(state);

        match result {
            Err(IoError::HostError(e))
                if matches!(e.kind(), io::ErrorKind::NotConnected | io::ErrorKind::WouldBlock) =>
            {
                // We know that the source is not readable so we need to update its readiness.
                socket.io_readiness.borrow_mut().readable = false;
                ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::DEFAULT)?;

                // On Windows hosts, `recv` can return WSAENOTCONN where EAGAIN or EWOULDBLOCK
                // would be returned on UNIX-like systems. We thus remap this error to an EWOULDBLOCK.
                interp_ok(Err(IoError::HostError(io::ErrorKind::WouldBlock.into())))
            }
            Ok(bytes_read)
                if !should_peek
                    && bytes_read < length
                    && bytes_read > 0
                    && !socket.io_readiness.borrow().read_closed =>
            {
                // We had a short read (and were not peeking). (Note that reading 0 bytes is guaranteed
                // to indicate EOF, and can never happen spuriously, so we have to exclude that case.
                // We also don't want to clear the readable readiness for sockets whose read end has
                // already been closed as those never block a read, i.e., they are always read-ready.)
                // On Unix hosts using the `epoll` and `kqueue` backends, a short read means that the
                // read buffer is empty. We update the readiness accordingly, which means that next time
                // we see "readable" we will report an edge. Some applications (e.g. tokio) rely on
                // this behavior; see
                // <https://github.com/tokio-rs/tokio/blob/HEAD/tokio/src/io/poll_evented.rs#L190-L210>
                if cfg!(any(
                    // epoll
                    target_os = "android",
                    target_os = "illumos",
                    target_os = "linux",
                    target_os = "redox",
                    // kqueue
                    target_os = "dragonfly",
                    target_os = "freebsd",
                    target_os = "ios",
                    target_os = "macos",
                    target_os = "netbsd",
                    target_os = "openbsd",
                    target_os = "tvos",
                    target_os = "visionos",
                    target_os = "watchos",
                )) {
                    socket.io_readiness.borrow_mut().readable = false;
                    ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::DEFAULT)?;
                } else {
                    // On hosts which don't use the `epoll` or `kqueue` backends, a short read
                    // doesn't imply an empty read buffer. However, the target we are emulating
                    // might guarantee this behavior. To prevent applications from being stuck on
                    // such targets waiting on a new readiness event, we emit a new edge which still
                    // contains a readable readiness. This should trick the applications into trying
                    // another read which would then return EWOULDBLOCK should it really be empty.
                    // This results in an unrealistic execution but we don't have another way of
                    // finding out whether the read buffer is empty. The "default case" of linux
                    // host and linux target isn't affected by this.
                    ecx.update_fd_readiness(socket.clone(), ReadinessUpdateFlags::FORCE_EDGE)?;
                }
                interp_ok(result)
            }
            result => interp_ok(result),
        }
    }

    // Execute the provided callback function when the socket is either in
    // [`SocketState::Connected`] or an error occurred.
    /// If the socket is currently neither in the [`SocketState::Connecting`] nor
    /// the [`SocketState::Connecting`] state, [`Err`] is returned.
    /// When the callback function is called with [`Ok`], then we're guaranteed
    /// that the socket is in the [`SocketState::Connected`] state.
    ///
    /// This method internally calls `ensure_not_failed` and thus an unsupported
    /// error is thrown should `socket` be in [`SocketState::ConnectionFailed`].
    ///
    /// This function can optionally also block until either an error occurred or
    /// the socket reached the [`SocketState::Connected`] state.
    fn ensure_connected(
        &mut self,
        socket: FileDescriptionRef<TcpSocket>,
        deadline: Option<Deadline>,
        foreign_name: &'static str,
        action: DynMachineCallback<'tcx, Result<(), ()>>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let state = socket.state.borrow();
        match &*state {
            SocketState::Connecting(_) => { /* fall-through to below */ }
            SocketState::Connected(_) => {
                drop(state);
                return action.call(ecx, Ok(()));
            }
            _ => {
                drop(state);
                ecx.ensure_not_failed(&socket, foreign_name)?;
                return action.call(ecx, Err(()));
            }
        };

        drop(state);

        // We're currently connecting. Since the underlying mio socket is non-blocking,
        // the only way to determine whether we are done connecting is by polling.

        ecx.block_thread_for_io(
            socket.clone(),
            BlockingIoInterest::Write,
            deadline,
            callback!(
                @capture<'tcx> {
                    socket: FileDescriptionRef<TcpSocket>,
                    foreign_name: &'static str,
                    action: DynMachineCallback<'tcx, Result<(), ()>>,
                } |ecx, kind: UnblockKind| {
                    // Remove the blocking I/O interest for unblocking this thread.
                    ecx.machine.blocking_io.remove_blocked_thread(socket.id(), ecx.machine.threads.active_thread());

                    if UnblockKind::TimedOut == kind {
                        // This then means that the socket is not yet connected.
                        return action.call(ecx, Err(()))
                    }

                    // The thread woke up because it's ready, indicating a writeable or error event.

                    let state = socket.state.borrow();
                    match &*state {
                        SocketState::Connecting(_) => { /* fall-through to below */ },
                        SocketState::Connected(_) => {
                            drop(state);
                            // This can happen because we blocked the thread:
                            // maybe another thread "upgraded" the connection in the meantime.
                            return action.call(ecx, Ok(()))
                        },
                        _ => {
                            drop(state);
                            // We ensured that we only block when we're currently connecting.
                            // Since this thread just got rescheduled, it could be that another
                            // thread realized that the connection failed and we're thus in
                            // an "invalid state".
                            ecx.ensure_not_failed(&socket, foreign_name)?;
                            return action.call(ecx, Err(()))
                        }
                    };

                    drop(state);

                    // Set `socket.error` if `socket` currently has an error.
                    ecx.update_last_error(&socket);

                    if socket.error.borrow().is_some() {
                        // There was an error during connecting.
                        // It's the program's responsibility to read SO_ERROR itself.
                        return action.call(ecx, Err(()))
                    }

                    // There was no error during connecting. Mio advises also reading the peer address
                    // to ensure that socket is actually connected and that it wasn't a spurious wake-up:
                    // <https://docs.rs/mio/latest/mio/net/struct.TcpStream.html#notes>
                    //
                    // Attempting to read the peer address would introduce an edge-case where the
                    // write end of the socket could already be shutdown before it received a
                    // writable event. When we then call [`TcpStream::peer_addr`] we receive an
                    // error. This would need extra state for storing whether the write end was
                    // manually closed using `shutdown`.
                    // Also, tokio doesn't read the peer address and everything seems to be fine,
                    // so we don't do that either:
                    // <https://github.com/tokio-rs/mio/issues/1942#issuecomment-4162607761>
                    // In other words, we are assuming that there will be no spurious
                    // wakeups while establishing the connection.

                    // The connection is established. Update the state.
                    let mut state = socket.state.borrow_mut();

                    // Temporarily use dummy state to take ownership of the stream.
                    let SocketState::Connecting(stream) = mem::replace(&mut *state, SocketState::None) else {
                        // At the start of the function we ensured that we're currently connecting.
                        unreachable!()
                    };
                    *state = SocketState::Connected(stream);
                    drop(state);

                    action.call(ecx, Ok(()))
                }
            ),
        )
    }

    /// Ensure that `socket` is not in the [`SocketState::ConnectionFailed`] state.
    /// If `socket` is currently in [`SocketState::ConnectionFailed`], an unsupported
    /// error is thrown.
    fn ensure_not_failed(
        &self,
        socket: &FileDescriptionRef<TcpSocket>,
        foreign_name: &'static str,
    ) -> InterpResult<'tcx> {
        if let SocketState::ConnectionFailed(_) = &*socket.state.borrow() {
            throw_unsup_format!(
                "{foreign_name}: sockets are in an unspecified state after a failed `connect`; \
                any operation on such a socket is thus unsupported"
            );
        } else {
            interp_ok(())
        }
    }

    /// Check whether the underlying host socket of `socket` contains an error.
    /// If there is an error, we store it in `socket.error`.
    ///
    /// Should `socket` be in the [`SocketState::Connecting`] state whilst there is
    /// an error on the host socket, we transition into the [`SocketState::ConnectionFailed`]
    /// state because we know that `socket` can no longer successfully establish a
    /// connection.
    fn update_last_error(&self, socket: &FileDescriptionRef<TcpSocket>) {
        let mut state = socket.state.borrow_mut();

        let new_error =
            state.as_socket_ref().take_error().expect("Reading SO_ERROR should not fail");
        let Some(new_error) = new_error else { return };

        // Store the error such that we can return it when
        // `getsockopt(SOL_SOCKET, SO_ERROR, ...)` is called on the socket.
        socket.error.replace(Some(new_error));

        if matches!(&*state, SocketState::Connecting(_)) {
            // After reading an error on a connecting socket, we know that
            // the connection won't be established anymore. By the POSIX
            // specification, the socket is now in an unspecified state.
            // We thus change the socket state to `ConnectionFailed`.

            // Temporarily use dummy state to take ownership of the stream.
            let SocketState::Connecting(stream) = mem::replace(&mut *state, SocketState::None)
            else {
                unreachable!()
            };
            *state = SocketState::ConnectionFailed(stream);
        }
    }

    /// Set the `option` socket option on level IPPROTO_TCP for `socket`.
    /// `value_ptr` points to the new value of the socket option, and `value_len`
    /// contains the amount of bytes the value uses at `value_ptr`.
    /// `socket` is a [`socket2::SockRef`] to the underlying host socket of
    /// the shimmed socket.
    /// `keepalive` contains the keepalive options of the TCP socket.
    fn set_tcp_socket_option(
        &self,
        option: i32,
        value_ptr: Pointer,
        value_len: u64,
        socket: socket2::SockRef<'_>,
        keepalive: &RefCell<TcpKeepaliveOptions>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        let ecx = self.eval_context_ref();

        let opt_tcp_nodelay = ecx.eval_libc_i32("TCP_NODELAY");
        let opt_tcp_keepidle = if matches!(ecx.tcx.sess.target.os, Os::MacOs) {
            // On macOS, the socket option is called TCP_KEEPALIVE instead of TCP_KEEPIDLE.
            ecx.eval_libc_i32("TCP_KEEPALIVE")
        } else {
            ecx.eval_libc_i32("TCP_KEEPIDLE")
        };
        let opt_tcp_keepintvl = ecx.eval_libc_i32("TCP_KEEPINTVL");
        let opt_tcp_keepcnt = ecx.eval_libc_i32("TCP_KEEPCNT");

        if matches!(ecx.tcx.sess.target.os, Os::Linux | Os::Android) {
            let opt_so_quickack = ecx.eval_libc_i32("TCP_QUICKACK");

            if option == opt_so_quickack {
                cfg_select! {
                    target_os = "linux" => {{
                        if value_len != 4 {
                            // Option value should be C-int which is usually 4 bytes.
                            return interp_ok(Err(LibcError("EINVAL")));
                        }
                        let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.i32);
                        let quickack = ecx.read_scalar(&option_value)?.to_i32()? != 0;

                        return interp_ok(
                            socket.set_tcp_quickack(quickack).map_err(IoError::HostError),
                        );
                    }},
                    _ => {
                        throw_unsup_format!(
                            "setsockopt: option TCP_QUICKACK is only supported on Linux hosts"
                        )
                    }
                }
            }
        }

        if option == opt_tcp_nodelay {
            if value_len != 4 {
                // Option value should be C-int which is usually 4 bytes.
                return interp_ok(Err(LibcError("EINVAL")));
            }
            let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.i32);
            let nodelay = ecx.read_scalar(&option_value)?.to_i32()? != 0;

            return interp_ok(socket.set_tcp_nodelay(nodelay).map_err(IoError::HostError));
        } else if option == opt_tcp_keepidle
            || option == opt_tcp_keepintvl
            || option == opt_tcp_keepcnt
        {
            let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.i32);
            let value = ecx.read_scalar(&option_value)?.to_u32()?;
            let mut keepalive = keepalive.borrow_mut();

            if option == opt_tcp_keepidle {
                keepalive.idle_time.replace(value);
            } else if option == opt_tcp_keepintvl {
                keepalive.retry_interval.replace(value);
            } else if option == opt_tcp_keepcnt {
                keepalive.retries.replace(value);
            } else {
                unreachable!()
            };

            return interp_ok(
                socket.set_tcp_keepalive(&keepalive.into_socket2()?).map_err(IoError::HostError),
            );
        }

        throw_unsup_format!("setsockopt: option {option:#x} is unsupported for level IPPROTO_TCP");
    }

    /// Get the `option` socket option on level IPPROTO_TCP for `socket`.
    /// `socket` is a [`socket2::SockRef`] to the underlying host socket of
    /// the shimmed socket.
    /// `keepalive` contains the keepalive options of the TCP socket.
    fn get_tcp_socket_option(
        &mut self,
        option: i32,
        socket: socket2::SockRef<'_>,
        keepalive: &RefCell<TcpKeepaliveOptions>,
    ) -> InterpResult<'tcx, Result<MPlaceTy<'tcx>, IoError>> {
        let ecx = self.eval_context_mut();

        let opt_tcp_nodelay = ecx.eval_libc_i32("TCP_NODELAY");
        let opt_tcp_keepidle = if matches!(ecx.tcx.sess.target.os, Os::MacOs) {
            // On macOS, the socket option is called TCP_KEEPALIVE instead of TCP_KEEPIDLE.
            ecx.eval_libc_i32("TCP_KEEPALIVE")
        } else {
            ecx.eval_libc_i32("TCP_KEEPIDLE")
        };
        let opt_tcp_keepintvl = ecx.eval_libc_i32("TCP_KEEPINTVL");
        let opt_tcp_keepcnt = ecx.eval_libc_i32("TCP_KEEPCNT");

        if matches!(ecx.tcx.sess.target.os, Os::Linux | Os::Android) {
            let opt_so_quickack = ecx.eval_libc_i32("TCP_QUICKACK");

            if option == opt_so_quickack {
                cfg_select! {
                    target_os = "linux" => {{
                        let quickack = match socket.tcp_quickack() {
                            Ok(quickack) => quickack,
                            Err(e) => return interp_ok(Err(IoError::HostError(e))),
                        };

                        // Allocate new buffer on the stack with the `i32` layout.
                        let value_buffer =
                            ecx.allocate(ecx.machine.layouts.i32, MemoryKind::Stack)?;
                        ecx.write_int(i32::from(quickack), &value_buffer)?;
                        return interp_ok(Ok(value_buffer));
                    }},
                    _ => {
                        throw_unsup_format!(
                            "getsockopt: option TCP_QUICKACK is only supported on Linux hosts"
                        )
                    }
                };
            }
        }

        if option == opt_tcp_nodelay {
            let nodelay = match socket.tcp_nodelay() {
                Ok(nodelay) => nodelay,
                Err(e) => return interp_ok(Err(IoError::HostError(e))),
            };

            // Allocate new buffer on the stack with the `i32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.i32, MemoryKind::Stack)?;
            ecx.write_int(i32::from(nodelay), &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        } else if option == opt_tcp_keepidle
            || option == opt_tcp_keepintvl
            || option == opt_tcp_keepcnt
        {
            let keepalive = keepalive.borrow();
            let val = if option == opt_tcp_keepidle {
                keepalive.idle_time.unwrap_or(0)
            } else if option == opt_tcp_keepintvl {
                keepalive.retry_interval.unwrap_or(0)
            } else if option == opt_tcp_keepcnt {
                keepalive.retries.unwrap_or(0)
            } else {
                unreachable!()
            };

            // Allocate new buffer on the stack with the `u32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.u32, MemoryKind::Stack)?;
            ecx.write_int(val, &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        }

        throw_unsup_format!("getsockopt: option {option:#x} is unsupported for level IPPROTO_TCP");
    }
}

impl SourceFileDescription for TcpSocket {
    fn with_source(&self, f: &mut dyn FnMut(&mut dyn Source) -> io::Result<()>) -> io::Result<()> {
        let mut state = self.state.borrow_mut();
        match &mut *state {
            SocketState::Listening(listener) => f(listener),
            SocketState::Connecting(stream)
            | SocketState::Connected(stream)
            | SocketState::ConnectionFailed(stream) => f(stream),
            // We never try adding a socket which is not backed by a real socket to the poll registry.
            _ => unreachable!(),
        }
    }

    fn get_readiness_mut(&self) -> RefMut<'_, Readiness> {
        self.io_readiness.borrow_mut()
    }
}
