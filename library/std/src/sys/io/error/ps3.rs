use crate::fmt;
use crate::io::ErrorKind;

pub fn errno() -> i32 {
    0
}

pub fn is_interrupted(code: i32) -> bool {
    code == ps3_sys::error::CELL_EINTR
}

pub fn decode_error_kind(code: i32) -> ErrorKind {
    use ps3_sys::error::*;
    match code {
        CELL_EAGAIN => ErrorKind::WouldBlock,
        CELL_EINVAL | CELL_EDOM | CELL_ERANGE | CELL_EILSEQ | CELL_E2BIG | CELL_EALIGN => {
            ErrorKind::InvalidInput
        }
        CELL_ENOSYS | CELL_ENOTSUP => ErrorKind::Unsupported,
        CELL_ENOMEM | CELL_EKRESOURCE => ErrorKind::OutOfMemory,
        CELL_ENOENT | CELL_ESRCH | CELL_ENOCHILD | CELL_ENXIO | CELL_ENODEV => ErrorKind::NotFound,
        CELL_EDEADLK => ErrorKind::Deadlock,
        CELL_EPERM | CELL_EACCES => ErrorKind::PermissionDenied,
        CELL_EBUSY => ErrorKind::ResourceBusy,
        CELL_ETIMEDOUT => ErrorKind::TimedOut,
        CELL_EISDIR => ErrorKind::IsADirectory,
        CELL_EEXIST => ErrorKind::AlreadyExists,
        CELL_ENOTCONN => ErrorKind::NotConnected,
        CELL_EINTR => ErrorKind::Interrupted,
        CELL_EFBIG => ErrorKind::FileTooLarge,
        CELL_EMLINK => ErrorKind::TooManyLinks,
        CELL_ENOSPC => ErrorKind::StorageFull,
        CELL_EPIPE => ErrorKind::BrokenPipe,
        CELL_EROFS => ErrorKind::ReadOnlyFilesystem,
        CELL_ESPIPE => ErrorKind::NotSeekable,
        CELL_ENOTDIR => ErrorKind::NotADirectory,
        CELL_EXDEV => ErrorKind::CrossesDevices,
        CELL_ENAMETOOLONG => ErrorKind::InvalidFilename,
        CELL_ENOTEMPTY => ErrorKind::DirectoryNotEmpty,
        _ => ErrorKind::Uncategorized,
    }
}

pub fn format_error(errno: i32, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "CellOS error {:#010x}", errno as u32)
}
