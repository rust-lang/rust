use std::cell::RefCell;
use std::io;
use std::net::{Shutdown, SocketAddr};
use std::time::Duration;

use rustc_abi::Size;
use rustc_target::spec::Os;

use crate::helpers::Flags;
use crate::shims::files::FdNum;
use crate::shims::unix::UnixFileDescription;
use crate::shims::unix::socket_address::EvalContextExt as _;
use crate::shims::unix::tcp_socket::{TcpKeepaliveOptions, TcpSocket};
use crate::shims::unix::udp_socket::UdpSocket;
use crate::shims::{FileDescription, FileDescriptionRef};
use crate::*;

/// Represents unix-specific socket file descriptions.
///
/// Not to be confused with Unix domain sockets.
pub trait UnixSocketFileDescription: UnixFileDescription {
    /// Bind the socket to `address`.
    fn bind<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _address: SocketAddr,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        throw_unsup_format!("cannot bind {}", self.name());
    }

    /// Start listening on the socket.
    /// `backlog` specifies how many pending incoming connections can exist at the same
    /// time before new requests are rejected.
    fn listen<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _backlog: i32,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        throw_unsup_format!("cannot listen on {}", self.name());
    }

    /// Accept an incoming connection on the socket.
    /// `is_client_sock_non_block` specifies whether the newly accepted client connection
    /// should be non-blocking.
    /// After a successful accept, `finish` should be called with a tuple containing the
    /// file descriptor of the peer socket and it's address.
    fn accept<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _is_client_sock_non_block: bool,
        _ecx: &mut MiriInterpCx<'tcx>,
        _finish: DynMachineCallback<'tcx, Result<(FdNum, SocketAddr), IoError>>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("cannot accept {}", self.name());
    }

    /// Connect the socket to `address`.
    fn connect<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _address: SocketAddr,
        _ecx: &mut MiriInterpCx<'tcx>,
        _finish: DynMachineCallback<'tcx, Result<(), IoError>>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("cannot connect {}", self.name());
    }

    /// Receive data on the socket into the given buffer `ptr` and return the socket
    /// address from where the data originated.
    /// `len` indicates how many bytes we should try to receive.
    /// `is_peek` specifies whether the receive removes the bytes from the receive buffer
    /// ([`false`]) or leaves them in the receive buffer ([`true`]).
    /// `is_non_block` specifies whether the receive operation is non-blocking.
    /// After a successful receive, `finish` should be called with a tuple containing the
    /// amount of bytes received and the socket address from where the data originated, should
    /// it be provided by the protocol.
    fn recv<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _ptr: Pointer,
        _len: u64,
        _is_peek: bool,
        _is_non_block: bool,
        _ecx: &mut MiriInterpCx<'tcx>,
        _finish: DynMachineCallback<'tcx, Result<(u64, Option<SocketAddr>), IoError>>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("cannot receive from {}", self.name());
    }

    /// Send data from the given buffer `ptr` into the socket.
    /// `len` indicates how many bytes we should try to send.
    /// `is_non_block` specifies whether the send operation is non-blocking.
    /// `dest_addr` optionally contains a socket address to which the data
    /// should be sent instead of the default destination address.
    /// After a successful send, `finish` should be called with the amount of bytes sent.
    fn send<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _ptr: Pointer,
        _len: u64,
        _is_non_block: bool,
        _dest_addr: Option<SocketAddr>,
        _ecx: &mut MiriInterpCx<'tcx>,
        _finish: DynMachineCallback<'tcx, Result<u64, IoError>>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("cannot send to {}", self.name());
    }

    /// Set the socket option `option` on `level`.
    /// `value_ptr` points to the new value of the socket option, and `value_len` contains
    /// the amount of bytes the value uses at `value_ptr`.
    fn setsockopt<'tcx>(
        self: FileDescriptionRef<Self>,
        _level: i32,
        _option: i32,
        _value_ptr: Pointer,
        _value_len: u64,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        throw_unsup_format!("cannot set socket option on {}", self.name());
    }

    /// Get the value of a socket option `option` on `level`.
    fn getsockopt<'tcx>(
        self: FileDescriptionRef<Self>,
        _level: i32,
        _option: i32,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<MPlaceTy<'tcx>, IoError>> {
        throw_unsup_format!("cannot get socket option for {}", self.name());
    }

    /// Get the local address of the socket.
    fn getsockname<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<SocketAddr, IoError>> {
        throw_unsup_format!("cannot get socket name for {}", self.name());
    }

    /// Get the remote address of the socket.
    fn getpeername<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _ecx: &mut MiriInterpCx<'tcx>,
        _finish: DynMachineCallback<'tcx, Result<SocketAddr, IoError>>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("cannot get peer name for {}", self.name());
    }

    /// Shut down the read and/or the write end of the socket.
    fn shutdown<'tcx>(
        self: FileDescriptionRef<Self>,
        _communicate_allowed: bool,
        _how: Shutdown,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        throw_unsup_format!("cannot shut down {}", self.name());
    }

    // Socket options from SOL_SOCKET which are supported by all socket kinds.

    /// Set the read timeout for the socket.
    /// If `timeout` is [`None`], then read operations should block indefinitely.
    /// Otherwise, read operations should block until `timeout` is expired.
    fn set_read_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
        _timeout: Option<Duration>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("setsockopt: option SO_RCVTIMEO is unsupported for {}", self.name())
    }

    /// Get the read timeout for the socket.
    fn get_read_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
    ) -> InterpResult<'tcx, Option<Duration>> {
        throw_unsup_format!("getsockopt: option SO_RCVTIMEO is unsupported for {}", self.name())
    }

    /// Set the write timeout for the socket.
    /// If `timeout` is [`None`], then write operations should block indefinitely.
    /// Otherwise, write operations should block until `timeout` is expired.
    fn set_write_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
        _timeout: Option<Duration>,
    ) -> InterpResult<'tcx> {
        throw_unsup_format!("setsockopt: option SO_SNDTIMEO is unsupported for {}", self.name())
    }

    /// Get the write timeout for the socket.
    fn get_write_timeout<'tcx>(
        self: FileDescriptionRef<Self>,
    ) -> InterpResult<'tcx, Option<Duration>> {
        throw_unsup_format!("getsockopt: option SO_SNDTIMEO is unsupported for {}", self.name())
    }

    /// Get the stored I/O error of the socket, if any exists.
    /// This method should consume the stored error.
    fn take_error<'tcx>(
        self: FileDescriptionRef<Self>,
        _ecx: &mut MiriInterpCx<'tcx>,
    ) -> InterpResult<'tcx, Option<io::Error>> {
        throw_unsup_format!("getsockopt: option SO_ERROR is unsupported for {}", self.name())
    }

    /// If the shimmed socket contains an underlying host socket, the `cb` callback
    /// function is invoked with a [`socket2::SockRef`] to the underlying host socket
    /// and [`Ok`] with the return value of the callback is returned.
    /// Otherwise, when the shimmed socket is not backed by a host socket, [`Err`] is
    /// returned.
    fn with_socket_ref<T>(&self, _cb: impl FnOnce(socket2::SockRef<'_>) -> T) -> Result<T, ()>
    where
        Self: Sized,
    {
        Err(())
    }
}

impl<'tcx> EvalContextExt<'tcx> for crate::MiriInterpCx<'tcx> {}
pub trait EvalContextExt<'tcx>: crate::MiriInterpCxExt<'tcx> {
    /// For more information on the arguments see the socket manpage:
    /// <https://linux.die.net/man/2/socket>
    fn socket(
        &mut self,
        domain: &OpTy<'tcx>,
        type_: &OpTy<'tcx>,
        protocol: &OpTy<'tcx>,
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let domain = ecx.read_scalar(domain)?.to_i32()?;
        let type_ = ecx.read_scalar(type_)?.to_i32()?;
        let protocol = ecx.read_scalar(protocol)?.to_i32()?;

        // Reject if isolation is enabled
        if let IsolatedOp::Reject(reject_with) = ecx.machine.isolated_op {
            ecx.reject_in_isolation("`socket`", reject_with)?;
            return ecx.set_errno_and_return_neg1_i32(LibcError("EACCES"));
        }

        let mut is_non_block = false;

        // Interpret the flags, which are stored in the type.
        let mut flags = Flags(type_);
        if matches!(
            ecx.tcx.sess.target.os,
            Os::Linux | Os::Android | Os::FreeBsd | Os::Solaris | Os::Illumos
        ) {
            // SOCK_NONBLOCK and SOCK_CLOEXEC only exist on Linux, Android, FreeBSD,
            // Solaris, and Illumos targets.
            if flags.take(ecx.eval_libc_i32("SOCK_NONBLOCK")) {
                is_non_block = true;
            }
            if flags.take(ecx.eval_libc_i32("SOCK_CLOEXEC")) {
                // We don't support `exec` so we can ignore this.
            }
        }
        // The remaining bits are the type.
        let type_ = flags.into_inner();

        let family = if domain == ecx.eval_libc_i32("AF_INET") {
            socket2::Domain::IPV4
        } else if domain == ecx.eval_libc_i32("AF_INET6") {
            socket2::Domain::IPV6
        } else {
            throw_unsup_format!(
                "socket: domain {:#x} is unsupported, only AF_INET and \
            AF_INET6 are allowed.",
                domain
            );
        };

        let fd_result = if type_ == ecx.eval_libc_i32("SOCK_STREAM") {
            if ![0, ecx.eval_libc_i32("IPPROTO_TCP")].contains(&protocol) {
                throw_unsup_format!(
                    "socket: socket protocol {protocol} is unsupported for \
                    streaming socket, only IPPROTO_TCP and 0 are allowed"
                );
            }

            TcpSocket::new(family, is_non_block, ecx).map(|fd| fd.as_unix())
        } else if type_ == ecx.eval_libc_i32("SOCK_DGRAM") {
            if ![0, ecx.eval_libc_i32("IPPROTO_UDP")].contains(&protocol) {
                throw_unsup_format!(
                    "socket: socket protocol {protocol} is unsupported for \
                    datagram socket, only IPPROTO_UDP and 0 are allowed"
                );
            }

            UdpSocket::new(family, is_non_block, ecx).map(|fd| fd.as_unix())
        } else {
            throw_unsup_format!(
                "socket: type {type_:#x} is unsupported, only SOCK_STREAM and SOCK_DGRAM are allowed",
            );
        };
        let fd = match fd_result {
            Ok(fd) => fd,
            Err(e) => return ecx.set_errno_and_return_neg1_i32(e),
        };
        let Some(fd_num) = ecx.machine.fds.insert(fd) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EMFILE"));
        };
        interp_ok(Scalar::from_i32(fd_num))
    }

    fn bind(
        &mut self,
        socket: &OpTy<'tcx>,
        address: &OpTy<'tcx>,
        address_len: &OpTy<'tcx>,
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let address = match ecx.read_socket_address(address, address_len, "bind")? {
            Ok(addr) => addr,
            Err(e) => return ecx.set_errno_and_return_neg1_i32(e),
        };

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EBADF"));
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("ENOTSOCK"));
        };

        match socket.bind(ecx.machine.communicate(), address, ecx)? {
            Ok(_) => interp_ok(Scalar::from_i32(0)),
            Err(e) => ecx.set_errno_and_return_neg1_i32(e),
        }
    }

    fn listen(&mut self, socket: &OpTy<'tcx>, backlog: &OpTy<'tcx>) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let backlog = ecx.read_scalar(backlog)?.to_i32()?;

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EBADF"));
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("ENOTSOCK"));
        };

        match socket.listen(ecx.machine.communicate(), backlog, ecx)? {
            Ok(_) => interp_ok(Scalar::from_i32(0)),
            Err(e) => ecx.set_errno_and_return_neg1_i32(e),
        }
    }

    declare_shim! {
        name: accept,
        sig: extern "C" fn(i32, *libc::sockaddr, *libc::socklen_t) -> i32,
        call: |ecx, args, dest| ecx.accept4(args, /* flags */ None, dest)
    }
    declare_shim! {
        name: accept4,
        sig: extern "C" fn(i32, *libc::sockaddr, *libc::socklen_t, i32) -> i32,
        call: |ecx, [args @ .., flags], dest| ecx.accept4(args, Some(flags), dest)
    }
    fn accept4(
        &mut self,
        [socket, address, address_len]: [&OpTy<'tcx>; 3],
        flags: Option<&OpTy<'tcx>>,
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let address_ptr = ecx.read_pointer(address)?;
        let address_len_place = ecx.deref_pointer(address_len)?;
        let flags = if let Some(flags) = flags { ecx.read_scalar(flags)?.to_i32()? } else { 0 };

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1(LibcError("ENOTSOCK"), dest);
        };

        let mut is_client_sock_nonblock = false;

        // Interpret the flags.
        let mut flags = Flags(flags);
        if matches!(
            ecx.tcx.sess.target.os,
            Os::Linux | Os::Android | Os::FreeBsd | Os::Solaris | Os::Illumos
        ) {
            // SOCK_NONBLOCK and SOCK_CLOEXEC only exist on Linux, Android, FreeBSD,
            // Solaris, and Illumos targets.
            if flags.take(ecx.eval_libc_i32("SOCK_NONBLOCK")) {
                is_client_sock_nonblock = true;
            }
            if flags.take(ecx.eval_libc_i32("SOCK_CLOEXEC")) {
                // We don't support `exec` so we can ignore this.
            }
        }
        flags.check_empty("`accept4`")?;

        let dest = dest.clone();
        socket.accept(
            ecx.machine.communicate(),
            is_client_sock_nonblock,
            ecx,
            callback!(
                @capture<'tcx> {
                    address_ptr: Pointer,
                    address_len_place: MPlaceTy<'tcx>,
                    dest: MPlaceTy<'tcx>
                } |ecx, result: Result<(FdNum, SocketAddr), IoError>| {
                    let (client_sockfd, address) = match result {
                        Ok(data) => data,
                        Err(e) => return ecx.set_errno_and_return_neg1(e, &dest),
                    };

                    if !ecx.ptr_is_null(address_ptr)? {
                        // We only attempt a write if the address pointer is not a null pointer.
                        // If the address pointer is a null pointer the user isn't interested in the
                        // address and we don't need to write anything.
                        ecx.write_socket_address(Some(&address), address_ptr, &address_len_place)?;
                    }

                    // We need to write the FD using the destination size since
                    // `syscall(SYS_accept4, ...)` returns a long which doesn't match
                    // the int returned from the `accept`/`accept4` syscalls.
                    // See <https://man7.org/linux/man-pages/man2/syscall.2.html>.
                    ecx.write_int(client_sockfd, &dest)
                }
            ),
        )
    }

    fn connect(
        &mut self,
        socket: &OpTy<'tcx>,
        address: &OpTy<'tcx>,
        address_len: &OpTy<'tcx>,
        // Location where the output scalar is written to.
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let address = match ecx.read_socket_address(address, address_len, "connect")? {
            Ok(address) => address,
            Err(e) => return ecx.set_errno_and_return_neg1(e, dest),
        };

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1(LibcError("ENOTSOCK"), dest);
        };

        let dest = dest.clone();

        socket.connect(
            ecx.machine.communicate(),
            address,
            ecx,
            callback!(
                @capture<'tcx> {
                    dest: MPlaceTy<'tcx>
                } |ecx, result: Result<(), IoError>| {
                    ecx.return_io_result_via_errno(result.map(|()| 0), &dest)
                }
            ),
        )
    }

    fn send(
        &mut self,
        socket: &OpTy<'tcx>,
        buffer: &OpTy<'tcx>,
        length: &OpTy<'tcx>,
        flags: &OpTy<'tcx>,
        dest_addr: Option<(&OpTy<'tcx>, &OpTy<'tcx>)>,
        // Location where the output scalar is written to.
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let buffer_ptr = ecx.read_pointer(buffer)?;
        let length = ecx.read_target_usize(length)?;
        let flags = ecx.read_scalar(flags)?.to_i32()?;

        let dest_addr = match dest_addr {
            Some((dest_addr, dest_addr_len)) => {
                let dest_addr_ptr = ecx.read_pointer(dest_addr)?;
                let dest_addr_len_int = ecx.read_int::<u64>(dest_addr_len)?;

                // POSIX says the destination is entirely ignored for TCP sockets, but that does not
                // match reality, so we eagerly read the destination when one is given.
                if ecx.ptr_is_null(dest_addr_ptr)? || dest_addr_len_int == 0 {
                    // If the address pointer is a nullptr or the address length is zero we ignore
                    // the destination address. BSDs return EINVAL when the address length is zero
                    // and the address pointer is an invalid pointer; that is so far away from what
                    // POSIX documents for TCP sockets that we do not try to emulate it.
                    None
                } else {
                    match ecx.read_socket_address(dest_addr, dest_addr_len, "sendto")? {
                        Ok(dest_addr) => Some(dest_addr),
                        Err(e) => return ecx.set_errno_and_return_neg1(e, dest),
                    }
                }
            }
            None => None,
        };

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1(LibcError("ENOTSOCK"), dest);
        };

        let mut is_non_block = false;

        // Interpret the flags.
        let mut flags = Flags(flags);
        if matches!(
            ecx.tcx.sess.target.os,
            Os::Linux | Os::Android | Os::FreeBsd | Os::Solaris | Os::Illumos
        ) {
            // MSG_NOSIGNAL and MSG_DONTWAIT only exist on Linux, Android, FreeBSD,
            // Solaris, and Illumos targets.
            if flags.take(ecx.eval_libc_i32("MSG_NOSIGNAL")) {
                // This is only needed to ensure that no EPIPE signal is sent when
                // trying to send into a stream which is no longer connected.
                // Since we don't support signals, we can ignore this.
            }
            if flags.take(ecx.eval_libc_i32("MSG_DONTWAIT")) {
                is_non_block = true;
            }
        }
        flags.check_empty("`send`")?;

        let dest = dest.clone();

        socket.send(
            ecx.machine.communicate(),
            buffer_ptr,
            length,
            is_non_block,
            dest_addr,
            ecx,
            callback!(
                @capture<'tcx> {
                    dest: MPlaceTy<'tcx>,
                } |ecx, result: Result<u64, IoError>| {
                    match result {
                        Ok(bytes_sent) =>
                            ecx.write_scalar(Scalar::from_target_isize(bytes_sent.try_into().unwrap(), ecx), &dest),
                        Err(e) => ecx.set_errno_and_return_neg1(e, &dest)
                    }
                }
            )
        )
    }

    fn recv(
        &mut self,
        socket: &OpTy<'tcx>,
        buffer: &OpTy<'tcx>,
        length: &OpTy<'tcx>,
        flags: &OpTy<'tcx>,
        dest_addr: Option<(&OpTy<'tcx>, &OpTy<'tcx>)>,
        // Location where the output scalar is written to.
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let buffer_ptr = ecx.read_pointer(buffer)?;
        let length = ecx.read_target_usize(length)?;
        let flags = ecx.read_scalar(flags)?.to_i32()?;

        let dest_addr = match dest_addr {
            Some((addr, addr_len)) => Some((ecx.read_pointer(addr)?, ecx.deref_pointer(addr_len)?)),
            None => None,
        };

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1(LibcError("ENOTSOCK"), dest);
        };

        // Interpret the flags.
        let mut flags = Flags(flags);
        let mut is_peek = false;
        let mut is_non_block = false;
        if flags.take(ecx.eval_libc_i32("MSG_PEEK")) {
            is_peek = true;
        }
        if matches!(ecx.tcx.sess.target.os, Os::Linux | Os::Android | Os::FreeBsd | Os::Illumos) {
            // MSG_CMSG_CLOEXEC only exists on Linux, Android, FreeBSD,
            // and Illumos targets.
            if flags.take(ecx.eval_libc_i32("MSG_CMSG_CLOEXEC")) {
                // We don't support `exec` so we can ignore this.
            }
        }
        if matches!(
            ecx.tcx.sess.target.os,
            Os::Linux | Os::Android | Os::FreeBsd | Os::Solaris | Os::Illumos
        ) {
            // MSG_DONTWAIT only exists on Linux, Android, FreeBSD, Solaris, and Illumos targets.
            if flags.take(ecx.eval_libc_i32("MSG_DONTWAIT")) {
                is_non_block = true;
            }
        }
        flags.check_empty("`recv`")?;

        let dest = dest.clone();

        socket.recv(
            ecx.machine.communicate(),
            buffer_ptr,
            length,
            is_peek,
            is_non_block,
            ecx,
            callback!(
                @capture<'tcx> {
                    dest_addr: Option<(Pointer, MPlaceTy<'tcx>)>,
                    dest: MPlaceTy<'tcx>,
                } |ecx, result: Result<(u64, Option<SocketAddr>), IoError>| {
                    let (bytes_received, mut origin_addr_opt) = match result {
                        Ok(data) => data,
                        Err(e) => return ecx.set_errno_and_return_neg1(e, &dest)
                    };

                    if let Some((addr_ptr, addr_len_mplace)) = dest_addr  {
                        if ecx.ptr_is_null(addr_ptr)? {
                            // When the `addr_ptr` is a null pointer the caller is not interested in
                            // the socket address.
                            origin_addr_opt = None;
                        }
                        // The recvfrom(3) man page specifies that "[...] the value stored in the object pointed to
                        // `address` is unspecified [...]" should the protocol not provide the source address of the message.
                        // In this case we do the same thing as the Linux implementation and simply don't write anything to the
                        // `addr_ptr` pointer and zero the `addr_len_mplace` place.
                        ecx.write_socket_address(origin_addr_opt.as_ref(), addr_ptr, &addr_len_mplace)?;
                    }

                    ecx.write_scalar(Scalar::from_target_isize(bytes_received.try_into().unwrap(), ecx), &dest)

                }
            ),
        )
    }

    fn setsockopt(
        &mut self,
        socket: &OpTy<'tcx>,
        level: &OpTy<'tcx>,
        option_name: &OpTy<'tcx>,
        option_value: &OpTy<'tcx>,
        option_len: &OpTy<'tcx>,
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let level = ecx.read_scalar(level)?.to_i32()?;
        let option_name = ecx.read_scalar(option_name)?.to_i32()?;
        let option_value_ptr = ecx.read_pointer(option_value)?;
        let Ok(option_len) = u64::try_from(ecx.read_int::<i128>(option_len)?) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EINVAL"));
        };

        // Check that the buffer has (at least) the given size.
        ecx.check_ptr_access(
            option_value_ptr,
            Size::from_bytes(option_len),
            CheckInAllocMsg::MemoryAccess,
        )?;

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EBADF"));
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("ENOTSOCK"));
        };

        let result = socket.setsockopt(level, option_name, option_value_ptr, option_len, ecx)?;
        match result {
            Ok(_) => interp_ok(Scalar::from_i32(0)),
            Err(e) => ecx.set_errno_and_return_neg1_i32(e),
        }
    }

    fn getsockopt(
        &mut self,
        socket: &OpTy<'tcx>,
        level: &OpTy<'tcx>,
        option_name: &OpTy<'tcx>,
        option_value: &OpTy<'tcx>,
        option_len_ptr: &OpTy<'tcx>,
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let level = ecx.read_scalar(level)?.to_i32()?;
        let option_name = ecx.read_scalar(option_name)?.to_i32()?;
        // These two pointers are used to return the value: `len_ptr` initially stores how much space
        // is available. If the actual value fits into that space, it is written to
        // `value_ptr` and `len_ptr` is updated to represent how many bytes
        // were actually written. If the value does not fit, it is silently truncated.
        // Also see <https://pubs.opengroup.org/onlinepubs/9799919799/functions/getsockopt.html>.
        let option_value_ptr = ecx.read_pointer(option_value)?;
        let option_len_place = ecx.deref_pointer(option_len_ptr)?;

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EBADF"));
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("ENOTSOCK"));
        };

        if ecx.ptr_is_null(option_value_ptr)? || ecx.ptr_is_null(option_len_place.ptr())? {
            // This socket option returns a value and thus we need to return EFAULT
            // when either the value or the length pointers are null pointers.
            return ecx.set_errno_and_return_neg1_i32(LibcError("EFAULT"));
        }

        let Ok(option_len) = u64::try_from(ecx.read_int::<i128>(&option_len_place)?) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EINVAL"));
        };

        // Check that the buffer has (at least) the given size.
        ecx.check_ptr_access(
            option_value_ptr,
            Size::from_bytes(option_len),
            CheckInAllocMsg::MemoryAccess,
        )?;

        // `socket.getsockopt` returns a temporary buffer as `option_value_ptr` might not point
        // to a large enough buffer, in which case we have to truncate.
        let value_mplace = match socket.getsockopt(level, option_name, ecx)? {
            Ok(value_mplace) => value_mplace,
            Err(e) => return ecx.set_errno_and_return_neg1_i32(e),
        };

        // Ensure that the alignment of the user-provided output buffer matches the alignment
        // of the temporary buffer returned from `socket.getsockopt`.
        ecx.check_ptr_align(option_value_ptr, value_mplace.layout.align)?;

        // Truncated size of the output value.
        let output_value_len = value_mplace.layout.size.min(Size::from_bytes(option_len));
        // Copy the truncated value into the buffer pointed to by `option_value_ptr`.
        ecx.mem_copy(
            value_mplace.ptr(),
            option_value_ptr,
            // Truncate the value to fit the provided buffer.
            output_value_len,
            // The buffers are guaranteed to not overlap since the `value_mplace`
            // was just newly allocated on the stack.
            true,
        )?;
        // Deallocate the value buffer as it was only needed to store the value and
        // copy it into the buffer pointed to by `option_value_ptr`.
        ecx.deallocate_ptr(value_mplace.ptr(), None, MemoryKind::Stack)?;

        // On output, the length pointer contains the amount of bytes written -- not the size
        // of the value before truncation.
        ecx.write_int(output_value_len.bytes(), &option_len_place)?;

        interp_ok(Scalar::from_i32(0))
    }

    fn getsockname(
        &mut self,
        socket: &OpTy<'tcx>,
        address: &OpTy<'tcx>,
        address_len: &OpTy<'tcx>,
    ) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let address_ptr = ecx.read_pointer(address)?;
        let address_len_place = ecx.deref_pointer(address_len)?;

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EBADF"));
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("ENOTSOCK"));
        };

        let address = match socket.getsockname(ecx.machine.communicate(), ecx)? {
            Ok(address) => address,
            Err(e) => return ecx.set_errno_and_return_neg1_i32(e),
        };

        ecx.write_socket_address(Some(&address), address_ptr, &address_len_place)
            .map(|()| Scalar::from_i32(0))
    }

    fn getpeername(
        &mut self,
        socket: &OpTy<'tcx>,
        address: &OpTy<'tcx>,
        address_len: &OpTy<'tcx>,
        // Location where the output scalar is written to.
        dest: &MPlaceTy<'tcx>,
    ) -> InterpResult<'tcx> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let address_ptr = ecx.read_pointer(address)?;
        let address_len_place = ecx.deref_pointer(address_len)?;

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1(LibcError("EBADF"), dest);
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1(LibcError("ENOTSOCK"), dest);
        };

        let dest = dest.clone();

        socket.getpeername(
            ecx.machine.communicate(),
            ecx,
            callback!(
                @capture<'tcx> {
                    address_ptr: Pointer,
                    address_len_place: MPlaceTy<'tcx>,
                    dest: MPlaceTy<'tcx>,
                } |ecx, result: Result<SocketAddr, IoError>| {
                    let address = match result {
                        Ok(address) => address,
                        Err(e) => return ecx.set_errno_and_return_neg1(e, &dest)
                    };

                    ecx.write_socket_address(
                        Some(&address),
                        address_ptr,
                        &address_len_place,
                    )?;
                    ecx.write_scalar(Scalar::from_i32(0), &dest)
                }
            ),
        )
    }

    fn shutdown(&mut self, socket: &OpTy<'tcx>, how: &OpTy<'tcx>) -> InterpResult<'tcx, Scalar> {
        let ecx = self.eval_context_mut();

        let socket = ecx.read_scalar(socket)?.to_i32()?;
        let how = ecx.read_scalar(how)?.to_i32()?;

        // Get the file handle
        let Some(fd) = ecx.machine.fds.get(socket) else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("EBADF"));
        };

        let Some(socket) = fd.as_unix().as_socket() else {
            return ecx.set_errno_and_return_neg1_i32(LibcError("ENOTSOCK"));
        };

        let is_read_shutdown = how == ecx.eval_libc_i32("SHUT_RD");
        let is_write_shutdown = how == ecx.eval_libc_i32("SHUT_WR");
        let is_read_write_shutdown = how == ecx.eval_libc_i32("SHUT_RDWR");

        let how = match () {
            _ if is_read_shutdown => Shutdown::Read,
            _ if is_write_shutdown => Shutdown::Write,
            _ if is_read_write_shutdown => Shutdown::Both,
            // An invalid value was passed to `how`.
            _ => return ecx.set_errno_and_return_neg1_i32(LibcError("EINVAL")),
        };

        match socket.shutdown(ecx.machine.communicate(), how, ecx)? {
            Ok(_) => interp_ok(Scalar::from_i32(0)),
            Err(e) => ecx.set_errno_and_return_neg1_i32(e),
        }
    }

    /// Set the `option` socket option on level SOL_SOCKET for `socket`.
    /// `value_ptr` points to the new value of the socket option, and `value_len`
    /// contains the amount of bytes the value uses at `value_ptr`.
    fn set_generic_socket_option<T: UnixSocketFileDescription>(
        &mut self,
        option: i32,
        value_ptr: Pointer,
        value_len: u64,
        socket: FileDescriptionRef<T>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        let ecx = self.eval_context_mut();

        let opt_so_rcvtimeo = ecx.eval_libc_i32("SO_RCVTIMEO");
        let opt_so_sndtimeo = ecx.eval_libc_i32("SO_SNDTIMEO");
        let opt_so_reuseaddr = ecx.eval_libc_i32("SO_REUSEADDR");
        let opt_so_linger = if matches!(ecx.tcx.sess.target.os, Os::MacOs) {
            // On macOS the SO_LINGER socket option sets the linger duration in kernel ticks
            // while the SO_LINGER_SEC socket option sets the linger duration in seconds.
            ecx.eval_libc_i32("SO_LINGER_SEC")
        } else {
            // For all other targets SO_LINGER sets the linger duration in seconds.
            ecx.eval_libc_i32("SO_LINGER")
        };
        let opt_so_keepalive = ecx.eval_libc_i32("SO_KEEPALIVE");

        if matches!(ecx.tcx.sess.target.os, Os::MacOs | Os::FreeBsd | Os::NetBsd) {
            // SO_NOSIGPIPE only exists on MacOS, FreeBSD, and NetBSD.
            let opt_so_nosigpipe = ecx.eval_libc_i32("SO_NOSIGPIPE");

            if option == opt_so_nosigpipe {
                if value_len != 4 {
                    // Option value should be C-int which is usually 4 bytes.
                    return interp_ok(Err(LibcError("EINVAL")));
                }
                let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.i32);
                let _val = ecx.read_scalar(&option_value)?.to_i32()?;
                // We entirely ignore this value since we do not support signals anyway.

                return interp_ok(Ok(()));
            }
        }

        if option == opt_so_rcvtimeo || option == opt_so_sndtimeo {
            let timeval_layout = ecx.libc_ty_layout("timeval");
            let option_value = ecx.ptr_to_mplace(value_ptr, timeval_layout);

            let timeout = match ecx.read_timeval(&option_value)? {
                None => return interp_ok(Err(LibcError("EINVAL"))),
                Some(Duration::ZERO) => None,
                Some(duration) => Some(duration),
            };

            if option == opt_so_rcvtimeo {
                socket.set_read_timeout(timeout)?;
            } else {
                socket.set_write_timeout(timeout)?;
            }

            return interp_ok(Ok(()));
        }

        if option == opt_so_reuseaddr {
            if value_len != 4 {
                // Option value should be C-int which is usually 4 bytes.
                return interp_ok(Err(LibcError("EINVAL")));
            }
            let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.i32);
            let reuse = ecx.read_scalar(&option_value)?.to_i32()? != 0;

            let result = socket.with_socket_ref(|s| s.set_reuse_address(reuse)).map_err(|()| {
                err_unsup_format!(
                    "setsockopt: option SO_REUSEADDR is unsupported for {}",
                    socket.name()
                )
            })?;
            return interp_ok(result.map_err(IoError::HostError));
        } else if option == opt_so_linger {
            let linger_layout = ecx.libc_ty_layout("linger");
            if value_len != linger_layout.size.bytes() {
                // Size should be equal to the size of a linger struct.
                return interp_ok(Err(LibcError("EINVAL")));
            }
            let option_value = ecx.ptr_to_mplace(value_ptr, linger_layout);

            let onoff_field = ecx.project_field_named(&option_value, "l_onoff")?;
            let onoff = ecx.read_scalar(&onoff_field)?.to_i32()? != 0;

            let linger_field = ecx.project_field_named(&option_value, "l_linger")?;
            let linger = ecx.read_scalar(&linger_field)?.to_i32()?;

            let linger = onoff.then_some(Duration::from_secs(u64::try_from(linger).unwrap()));

            let result = socket.with_socket_ref(|s| s.set_linger(linger)).map_err(|()| {
                err_unsup_format!(
                    "setsockopt: option SO_LINGER is unsupported for {}",
                    socket.name()
                )
            })?;
            return interp_ok(result.map_err(IoError::HostError));
        } else if option == opt_so_keepalive {
            if value_len != 4 {
                // Option value should be C-int which is usually 4 bytes.
                return interp_ok(Err(LibcError("EINVAL")));
            }
            let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.i32);
            let keepalive = ecx.read_scalar(&option_value)?.to_i32()? != 0;

            let result = socket.with_socket_ref(|s| s.set_keepalive(keepalive)).map_err(|()| {
                err_unsup_format!(
                    "setsockopt: option SO_KEEPALIVE is unsupported for {}",
                    socket.name()
                )
            })?;
            return interp_ok(result.map_err(IoError::HostError));
        }

        throw_unsup_format!("setsockopt: option {option:#x} is unsupported for level SOL_SOCKET");
    }

    /// Set the `option` socket option on level IPPROTO_IP for `socket`.
    /// `value_ptr` points to the new value of the socket option, and `value_len`
    /// contains the amount of bytes the value uses at `value_ptr`.
    /// `socket` is a [`socket2::SockRef`] to the underlying host socket of
    /// the shimmed socket.
    fn set_ipv4_socket_option(
        &self,
        option: i32,
        value_ptr: Pointer,
        value_len: u64,
        socket: socket2::SockRef<'_>,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        let ecx = self.eval_context_ref();

        let opt_ip_ttl = ecx.eval_libc_i32("IP_TTL");

        if option == opt_ip_ttl {
            if value_len != 4 {
                // Option value should be C-uint which is usually 4 bytes.
                return interp_ok(Err(LibcError("EINVAL")));
            }
            let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.u32);
            let ttl = ecx.read_scalar(&option_value)?.to_u32()?;

            return interp_ok(socket.set_ttl_v4(ttl).map_err(IoError::HostError));
        }

        throw_unsup_format!("setsockopt: option {option:#x} is unsupported for level IPPROTO_IP",);
    }

    /// Set the `option` socket option on level IPPROTO_IPV6 for `socket`.
    /// `value_ptr` points to the new value of the socket option, and `value_len`
    /// contains the amount of bytes the value uses at `value_ptr`.
    /// `socket` is a [`socket2::SockRef`] to the underlying host socket of
    /// the shimmed socket.
    /// `supports_multicast` specifies whether the protocol of `socket` supports
    /// multicast transmissions or not.
    fn set_ipv6_socket_option(
        &self,
        option: i32,
        value_ptr: Pointer,
        value_len: u64,
        socket: socket2::SockRef<'_>,
        supports_multicast: bool,
    ) -> InterpResult<'tcx, Result<(), IoError>> {
        let ecx = self.eval_context_ref();

        let opt_ipv6_unicast_hops = ecx.eval_libc_i32("IPV6_UNICAST_HOPS");
        let opt_ipv6_multicast_hops = ecx.eval_libc_i32("IPV6_MULTICAST_HOPS");

        if option == opt_ipv6_unicast_hops || option == opt_ipv6_multicast_hops {
            if value_len != 4 {
                // Option value should be C-uint which is usually 4 bytes.
                return interp_ok(Err(LibcError("EINVAL")));
            }
            let option_value = ecx.ptr_to_mplace(value_ptr, ecx.machine.layouts.u32);
            let hop_limit = ecx.read_scalar(&option_value)?.to_u32()?;

            if option == opt_ipv6_unicast_hops {
                return interp_ok(
                    socket.set_unicast_hops_v6(hop_limit).map_err(IoError::HostError),
                );
            } else if supports_multicast {
                return interp_ok(
                    socket.set_multicast_hops_v6(hop_limit).map_err(IoError::HostError),
                );
            } else {
                // Attempting to set IPV6_MULTICAST_HOPS on a socket which does not support multicast
                // results in a ENOPROTOOPT.
                return interp_ok(Err(LibcError("ENOPROTOOPT")));
            }
        }

        throw_unsup_format!("setsockopt: option {option:#x} is unsupported for level IPPROTO_IPV6",);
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
                keepalive.time.replace(Duration::from_secs(u64::from(value)));
            } else if option == opt_tcp_keepintvl {
                keepalive.interval.replace(Duration::from_secs(u64::from(value)));
            } else if option == opt_tcp_keepcnt {
                keepalive.retries.replace(value);
            };

            return interp_ok(
                socket
                    .set_tcp_keepalive(&socket2::TcpKeepalive::from(&*keepalive))
                    .map_err(IoError::HostError),
            );
        }

        throw_unsup_format!("setsockopt: option {option:#x} is unsupported for level IPPROTO_TCP");
    }

    /// Get the `option` socket option on level SOL_SOCKET for `socket`.
    fn get_generic_socket_option<T: UnixSocketFileDescription>(
        &mut self,
        option: i32,
        socket: FileDescriptionRef<T>,
    ) -> InterpResult<'tcx, Result<MPlaceTy<'tcx>, IoError>> {
        let ecx = self.eval_context_mut();

        let opt_so_error = ecx.eval_libc_i32("SO_ERROR");
        let opt_so_rcvtimeo = ecx.eval_libc_i32("SO_RCVTIMEO");
        let opt_so_sndtimeo = ecx.eval_libc_i32("SO_SNDTIMEO");
        let opt_so_reuseaddr = ecx.eval_libc_i32("SO_REUSEADDR");
        let opt_so_linger = if matches!(ecx.tcx.sess.target.os, Os::MacOs) {
            // On macOS the SO_LINGER socket option sets the linger duration in kernel ticks
            // while the SO_LINGER_SEC socket option sets the linger duration in seconds.
            ecx.eval_libc_i32("SO_LINGER_SEC")
        } else {
            // For all other targets SO_LINGER sets the linger duration in seconds.
            ecx.eval_libc_i32("SO_LINGER")
        };
        let opt_so_keepalive = ecx.eval_libc_i32("SO_KEEPALIVE");

        if option == opt_so_error {
            let return_value = match socket.take_error(ecx)? {
                Some(err) => ecx.io_error_to_errnum(err)?.to_i32()?,
                // If there is no error, we return 0 as the option value.
                None => 0,
            };

            // Allocate new buffer on the stack with the `i32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.i32, MemoryKind::Stack)?;
            ecx.write_int(return_value, &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        } else if option == opt_so_rcvtimeo || option == opt_so_sndtimeo {
            let timeout = if option == opt_so_rcvtimeo {
                socket.get_read_timeout()?
            } else {
                socket.get_write_timeout()?
            }
            .unwrap_or_default();

            let secs = timeout.as_secs();
            let usecs = timeout.subsec_micros();

            let timeval_layout = ecx.libc_ty_layout("timeval");
            // Allocate new buffer on the stack with the `timeval` layout.
            let timeval_buffer = ecx.allocate(timeval_layout, MemoryKind::Stack)?;

            let sec_field = ecx.project_field_named(&timeval_buffer, "tv_sec")?;
            ecx.write_int(secs, &sec_field)?;

            let usec_field = ecx.project_field_named(&timeval_buffer, "tv_usec")?;
            ecx.write_int(usecs, &usec_field)?;

            return interp_ok(Ok(timeval_buffer));
        }

        if option == opt_so_reuseaddr {
            let reuse = match socket.with_socket_ref(|s| s.reuse_address()) {
                Ok(Ok(reuse)) => reuse,
                Ok(Err(e)) => return interp_ok(Err(IoError::HostError(e))),
                Err(()) =>
                    throw_unsup_format!(
                        "getsockopt: option SO_REUSEADDR is unsupported for {}",
                        socket.name()
                    ),
            };

            // Allocate new buffer on the stack with the `i32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.i32, MemoryKind::Stack)?;
            ecx.write_int(i32::from(reuse), &value_buffer)?;

            return interp_ok(Ok(value_buffer));
        } else if option == opt_so_linger {
            let linger = match socket.with_socket_ref(|s| s.linger()) {
                Ok(Ok(linger)) => linger,
                Ok(Err(e)) => return interp_ok(Err(IoError::HostError(e))),
                Err(()) =>
                    throw_unsup_format!(
                        "getsockopt: option SO_LINGER is unsupported for {}",
                        socket.name()
                    ),
            };

            let linger_layout = ecx.libc_ty_layout("linger");
            // Allocate new buffer on the stack with the `linger` layout.
            let linger_buffer = ecx.allocate(linger_layout, MemoryKind::Stack)?;

            let onoff_field = ecx.project_field_named(&linger_buffer, "l_onoff")?;
            let onoff = i32::from(linger.is_some());
            ecx.write_int(onoff, &onoff_field)?;

            let linger_field = ecx.project_field_named(&linger_buffer, "l_linger")?;
            let secs = i32::try_from(linger.unwrap_or_default().as_secs()).unwrap();
            ecx.write_int(secs, &linger_field)?;

            return interp_ok(Ok(linger_buffer));
        } else if option == opt_so_keepalive {
            let keepalive = match socket.with_socket_ref(|s| s.keepalive()) {
                Ok(Ok(keepalive)) => keepalive,
                Ok(Err(e)) => return interp_ok(Err(IoError::HostError(e))),
                Err(()) =>
                    throw_unsup_format!(
                        "getsockopt: option SO_KEEPALIVE is unsupported for {}",
                        socket.name()
                    ),
            };

            // Allocate new buffer on the stack with the `i32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.i32, MemoryKind::Stack)?;
            ecx.write_int(i32::from(keepalive), &value_buffer)?;

            return interp_ok(Ok(value_buffer));
        }

        throw_unsup_format!("getsockopt: option {option:#x} is unsupported for level SOL_SOCKET",);
    }

    /// Get the `option` socket option on level IPPROTO_IP for `socket`.
    /// `socket` is a [`socket2::SockRef`] to the underlying host socket of
    /// the shimmed socket.
    fn get_ipv4_socket_option(
        &mut self,
        option: i32,
        socket: socket2::SockRef<'_>,
    ) -> InterpResult<'tcx, Result<MPlaceTy<'tcx>, IoError>> {
        let ecx = self.eval_context_mut();

        let opt_ip_ttl = ecx.eval_libc_i32("IP_TTL");

        if option == opt_ip_ttl {
            let ttl = match socket.ttl_v4() {
                Ok(ttl) => ttl,
                Err(e) => return interp_ok(Err(IoError::HostError(e))),
            };

            // Allocate new buffer on the stack with the `u32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.u32, MemoryKind::Stack)?;
            ecx.write_int(ttl, &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        }

        throw_unsup_format!("getsockopt: option {option:#x} is unsupported for level IPPROTO_IP",);
    }

    /// Get the `option` socket option on level IPPROTO_IPV6 for `socket`.
    /// `socket` is a [`socket2::SockRef`] to the underlying host socket of
    /// the shimmed socket.
    /// `supports_multicast` specifies whether the protocol of `socket` supports
    /// multicast transmissions or not.
    fn get_ipv6_socket_option(
        &mut self,
        option: i32,
        socket: socket2::SockRef<'_>,
        supports_multicast: bool,
    ) -> InterpResult<'tcx, Result<MPlaceTy<'tcx>, IoError>> {
        let ecx = self.eval_context_mut();

        let opt_ipv6_unicast_hops = ecx.eval_libc_i32("IPV6_UNICAST_HOPS");
        let opt_ipv6_multicast_hops = ecx.eval_libc_i32("IPV6_MULTICAST_HOPS");

        if option == opt_ipv6_unicast_hops || option == opt_ipv6_multicast_hops {
            let hops_result = if option == opt_ipv6_unicast_hops {
                socket.unicast_hops_v6()
            } else if supports_multicast {
                socket.multicast_hops_v6()
            } else {
                // Attempting to read IPV6_MULTICAST_HOPS from a socket which does not support multicast
                // results in a ENOPROTOOPT.
                return interp_ok(Err(LibcError("ENOPROTOOPT")));
            };

            let hops = match hops_result {
                Ok(hops) => hops,
                Err(e) => return interp_ok(Err(IoError::HostError(e))),
            };

            // Allocate new buffer on the stack with the `u32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.u32, MemoryKind::Stack)?;
            ecx.write_int(hops, &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        }

        throw_unsup_format!("getsockopt: option {option:#x} is unsupported for level IPPROTO_IPV6",);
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
        } else if option == opt_tcp_keepidle || option == opt_tcp_keepintvl {
            let keepalive = keepalive.borrow();
            let duration = if option == opt_tcp_keepidle {
                keepalive.time.unwrap_or(Duration::ZERO)
            } else {
                keepalive.interval.unwrap_or(Duration::ZERO)
            };

            // Allocate new buffer on the stack with the `u32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.u32, MemoryKind::Stack)?;
            ecx.write_int(u32::try_from(duration.as_secs()).unwrap(), &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        } else if option == opt_tcp_keepcnt {
            let keepcnt = match socket.tcp_keepalive_retries() {
                Ok(keepcnt) => keepcnt,
                Err(e) => return interp_ok(Err(IoError::HostError(e))),
            };

            // Allocate new buffer on the stack with the `u32` layout.
            let value_buffer = ecx.allocate(ecx.machine.layouts.u32, MemoryKind::Stack)?;
            ecx.write_int(keepcnt, &value_buffer)?;
            return interp_ok(Ok(value_buffer));
        }

        throw_unsup_format!("getsockopt: option {option:#x} is unsupported for level IPPROTO_TCP");
    }
}

/// Get the deadline for an action (e.g. reading or writing).
/// When `is_non_block` is [`true`], the returned deadline is "now", i.e.,
/// we wake up immediately if the action cannot be completed.
/// If `action_timeout` is `Some(duration)`, the returned deadline is in the
/// future, at now + `duration`. Otherwise, no deadline ([`None`]) is
/// returned, indicating that the action can block indefinitely.
pub(crate) fn socket_action_deadline<'tcx>(
    ecx: &MiriInterpCx<'tcx>,
    is_non_block: bool,
    action_timeout: Option<Duration>,
) -> Option<Deadline> {
    if is_non_block {
        // Non-blocking sockets always have a zero timeout.
        Some(ecx.machine.monotonic_clock.now().into())
    } else {
        action_timeout.map(|duration| ecx.machine.monotonic_clock.now().add_lossy(duration).into())
    }
}
