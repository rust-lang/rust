use crate::fmt;
use crate::io::ErrorKind;

pub fn errno() -> i32 {
    0
}

pub fn is_interrupted(code: i32) -> bool {
    code == ps3_sys::error::CELL_EINTR || code == ps3_sys::net::SYS_NET_EINTR
}

pub fn decode_error_kind(code: i32) -> ErrorKind {
    use ps3_sys::error::*;
    use ps3_sys::net::*;
    match code {
        CELL_EAGAIN | SYS_NET_EAGAIN => ErrorKind::WouldBlock,
        CELL_EINVAL | CELL_EDOM | CELL_ERANGE | CELL_EILSEQ | CELL_E2BIG | CELL_EALIGN
        | SYS_NET_EINVAL | SYS_NET_EBADF | SYS_NET_ENOTSOCK => ErrorKind::InvalidInput,
        CELL_ENOSYS | CELL_ENOTSUP | SYS_NET_EOPNOTSUPP | SYS_NET_EAFNOSUPPORT
        | SYS_NET_ENOPROTOOPT => ErrorKind::Unsupported,
        CELL_ENOMEM | CELL_EKRESOURCE | SYS_NET_ENOMEM => ErrorKind::OutOfMemory,
        CELL_ENOENT | CELL_ESRCH | CELL_ENOCHILD | CELL_ENXIO | CELL_ENODEV | SYS_NET_ENOENT => {
            ErrorKind::NotFound
        }
        CELL_EDEADLK => ErrorKind::Deadlock,
        CELL_EPERM | CELL_EACCES | SYS_NET_EPERM | SYS_NET_EACCES => ErrorKind::PermissionDenied,
        CELL_EBUSY | SYS_NET_EBUSY => ErrorKind::ResourceBusy,
        CELL_ETIMEDOUT | SYS_NET_ETIMEDOUT => ErrorKind::TimedOut,
        CELL_EISDIR => ErrorKind::IsADirectory,
        CELL_EEXIST => ErrorKind::AlreadyExists,
        CELL_ENOTCONN | SYS_NET_ENOTCONN => ErrorKind::NotConnected,
        CELL_EINTR | SYS_NET_EINTR => ErrorKind::Interrupted,
        CELL_EFBIG => ErrorKind::FileTooLarge,
        CELL_EMLINK => ErrorKind::TooManyLinks,
        CELL_ENOSPC => ErrorKind::StorageFull,
        CELL_EPIPE | SYS_NET_EPIPE => ErrorKind::BrokenPipe,
        CELL_EROFS => ErrorKind::ReadOnlyFilesystem,
        CELL_ESPIPE => ErrorKind::NotSeekable,
        CELL_ENOTDIR => ErrorKind::NotADirectory,
        CELL_EXDEV => ErrorKind::CrossesDevices,
        CELL_ENAMETOOLONG => ErrorKind::InvalidFilename,
        CELL_ENOTEMPTY => ErrorKind::DirectoryNotEmpty,
        SYS_NET_EADDRINUSE => ErrorKind::AddrInUse,
        SYS_NET_EADDRNOTAVAIL => ErrorKind::AddrNotAvailable,
        SYS_NET_ENETDOWN => ErrorKind::NetworkDown,
        SYS_NET_ENETUNREACH => ErrorKind::NetworkUnreachable,
        SYS_NET_ECONNABORTED => ErrorKind::ConnectionAborted,
        SYS_NET_ECONNRESET => ErrorKind::ConnectionReset,
        SYS_NET_ECONNREFUSED => ErrorKind::ConnectionRefused,
        SYS_NET_EHOSTUNREACH => ErrorKind::HostUnreachable,
        _ => ErrorKind::Uncategorized,
    }
}

pub fn format_error(errno: i32, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if errno < 0 {
        write!(f, "CellOS error {:#010x}", errno as u32)
    } else {
        write!(f, "sys_net error {errno}")
    }
}
