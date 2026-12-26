use libc::{
    O_APPEND, O_CREAT, O_RDONLY, O_RDWR, O_TRUNC, O_WRONLY, SEEK_CUR, SEEK_END, SEEK_SET,
    SFS_ERROR_GENERIC, SFS_FS_ERROR, SFS_NO_FILE, SFS_NO_MEMORY, SFS_VERI_HMAC_ERROR,
    qsee_sfs_error, qsee_sfs_getSize, qsee_sfs_open, qsee_sfs_read, qsee_sfs_rm, qsee_sfs_seek,
    qsee_sfs_write,
};

use super::{FilePermissions, FileTimes, FileType};
use crate::ffi::CStr;
use crate::fmt;
use crate::fs::TryLockError;
use crate::io::{self, BorrowedCursor, ErrorKind, IoSlice, IoSliceMut, SeekFrom};
use crate::os::qtee::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use crate::os::raw::c_int;
use crate::path::Path;
use crate::sys::helpers::run_path_with_cstr;
use crate::sys::time::SystemTime;
use crate::sys::{unsupported, unsupported_err};

const E_SUCCESS: c_int = 0;
const E_FAILURE: c_int = -1;

#[repr(transparent)]
pub struct File(OwnedFd);

#[derive(Debug, Clone, Copy)]
pub struct FileAttr {
    size: u32,
}

#[derive(Clone, Debug)]
pub struct OpenOptions {
    read: bool,
    write: bool,
    append: bool,
    truncate: bool,
    create: bool,
    create_new: bool,
    pub(in crate::sys::fs) nofollow: bool,
}

impl FileAttr {
    pub fn size(&self) -> u64 {
        self.size as u64
    }

    pub fn perm(&self) -> FilePermissions {
        FilePermissions
    }

    pub fn file_type(&self) -> FileType {
        FileType
    }

    pub fn modified(&self) -> io::Result<SystemTime> {
        unsupported()
    }

    pub fn accessed(&self) -> io::Result<SystemTime> {
        unsupported()
    }

    pub fn created(&self) -> io::Result<SystemTime> {
        unsupported()
    }
}

impl OpenOptions {
    pub fn new() -> OpenOptions {
        OpenOptions {
            read: false,
            write: false,
            append: false,
            truncate: false,
            create: false,
            create_new: false,
            nofollow: false,
        }
    }

    pub fn read(&mut self, read: bool) {
        self.read = read;
    }
    pub fn write(&mut self, write: bool) {
        self.write = write;
    }
    pub fn append(&mut self, append: bool) {
        self.append = append;
    }
    pub fn truncate(&mut self, truncate: bool) {
        self.truncate = truncate;
    }
    pub fn create(&mut self, create: bool) {
        self.create = create;
        self.create_new = false;
    }
    pub fn create_new(&mut self, create_new: bool) {
        self.create = create_new;
        self.create_new = create_new;
    }
    pub fn nofollow(&mut self, nofollow: bool) {
        // There's no symlink support for SFS
        self.nofollow = nofollow;
    }

    fn get_access_mode(&self) -> io::Result<c_int> {
        match (self.read, self.write, self.append) {
            (true, false, false) => Ok(O_RDONLY),
            (false, true, false) => Ok(O_WRONLY),
            (true, true, false) => Ok(O_RDWR),
            (false, _, true) => Ok(O_WRONLY | O_APPEND),
            (true, _, true) => Ok(O_RDWR | O_APPEND),
            (false, false, false) => {
                Err(io::const_error!(ErrorKind::InvalidInput, "invalid access mode"))
            }
        }
    }

    fn get_creation_mode(&self) -> io::Result<c_int> {
        match (self.write, self.append) {
            (true, false) => {}
            (false, _) => {
                if self.truncate || self.create || self.create_new {
                    return Err(
                        io::const_error!(ErrorKind::InvalidInput, "invalid creation mode",),
                    );
                }
            }
            (true, true) => {
                if self.truncate && !self.create_new {
                    return Err(
                        io::const_error!(ErrorKind::InvalidInput, "invalid creation mode",),
                    );
                }
            }
        }

        Ok(match (self.create, self.truncate) {
            (false, false) => 0,
            (true, false) => O_CREAT,
            (false, true) => O_TRUNC,
            (true, true) => O_CREAT | O_TRUNC,
        })
    }
}

impl File {
    #[inline]
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    pub fn open(path: &Path, opts: &OpenOptions) -> io::Result<File> {
        if opts.create_new
            && !run_path_with_cstr(path, &|path| File::open_c(path, 0i32))
                .is_err_and(|e| e.kind() == ErrorKind::NotFound)
        {
            return Err(ErrorKind::AlreadyExists.into());
        }

        let mut flags = opts.get_access_mode()?;
        flags |= opts.get_creation_mode()?;
        run_path_with_cstr(path, &|path| File::open_c(path, flags))
    }

    #[cold]
    fn get_error_c(fd: RawFd) -> io::Error {
        const GENERIC: i32 = SFS_ERROR_GENERIC as i32;
        const NO_MEMORY: i32 = SFS_NO_MEMORY as i32;
        const FS_ERROR: i32 = SFS_FS_ERROR as i32;
        const NO_FILE: i32 = SFS_NO_FILE as i32;
        const VERIFICATION_FAILED: i32 = SFS_VERI_HMAC_ERROR as i32;

        match unsafe { qsee_sfs_error(fd) } {
            GENERIC => ErrorKind::Other.into(),
            NO_MEMORY => ErrorKind::OutOfMemory.into(),
            FS_ERROR => ErrorKind::BrokenPipe.into(),
            NO_FILE => ErrorKind::NotFound.into(),
            VERIFICATION_FAILED => io::const_error!(
                ErrorKind::InvalidData,
                "HMAC verification failed, data is tampered."
            ),
            _ => unreachable!("SFS returned unknown error code."),
        }
    }

    #[inline]
    fn c_abi(&self, ret: i32) -> io::Result<i32> {
        if ret != E_FAILURE { Ok(ret) } else { Err(Self::get_error_c(self.as_raw_fd())) }
    }

    fn open_c(path: &CStr, flags: c_int) -> io::Result<File> {
        let fd = unsafe { qsee_sfs_open(path.as_ptr().cast(), flags) };
        match fd {
            0 => Err(Self::get_error_c(0)),
            rawfd => Ok(File(unsafe { OwnedFd::from_raw_fd(rawfd) })),
        }
    }

    fn unlink_c(path: &CStr) -> io::Result<()> {
        match unsafe { qsee_sfs_rm(path.as_ptr().cast()) } {
            E_SUCCESS => Ok(()),
            _ => Err(Self::get_error_c(0)),
        }
    }

    pub fn file_attr(&self) -> io::Result<FileAttr> {
        let mut size = 0;
        match unsafe { qsee_sfs_getSize(self.as_raw_fd(), &mut size) } {
            E_SUCCESS => Ok(FileAttr { size }),
            _ => Err(Self::get_error_c(self.as_raw_fd())),
        }
    }

    pub fn fsync(&self) -> io::Result<()> {
        unsupported()
    }

    pub fn datasync(&self) -> io::Result<()> {
        unsupported()
    }

    pub fn truncate(&self, _size: u64) -> io::Result<()> {
        unsupported()
    }

    pub fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        let readable = core::cmp::min(buf.len(), c_int::MAX as usize) as c_int;
        unsafe {
            Ok(self.c_abi(qsee_sfs_read(self.as_raw_fd(), buf.as_mut_ptr().cast(), readable))?
                as usize)
        }
    }

    pub fn read_vectored(&self, bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        crate::io::default_read_vectored(|buf| self.read(buf), bufs)
    }

    #[inline]
    pub fn is_read_vectored(&self) -> bool {
        false
    }

    pub fn read_buf(&self, cursor: BorrowedCursor<'_, u8>) -> io::Result<()> {
        crate::io::default_read_buf(|buf| self.read(buf), cursor)
    }

    pub fn write(&self, buf: &[u8]) -> io::Result<usize> {
        let writeable = core::cmp::min(buf.len(), c_int::MAX as usize) as c_int;
        unsafe {
            Ok(self.c_abi(qsee_sfs_write(self.as_raw_fd(), buf.as_ptr().cast(), writeable))?
                as usize)
        }
    }

    pub fn write_vectored(&self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        crate::io::default_write_vectored(|buf| self.write(buf), bufs)
    }

    #[inline]
    pub fn is_write_vectored(&self) -> bool {
        false
    }

    pub fn flush(&self) -> io::Result<()> {
        unsupported()
    }

    pub fn seek(&self, pos: SeekFrom) -> io::Result<u64> {
        let (whence, off) = match pos {
            SeekFrom::Start(off) => (SEEK_SET, off.try_into()),
            SeekFrom::End(off) => (SEEK_END, off.try_into()),
            SeekFrom::Current(off) => (SEEK_CUR, off.try_into()),
        };

        unsafe {
            Ok(self.c_abi(qsee_sfs_seek(
                self.as_raw_fd(),
                off.map_err(|_| ErrorKind::NotSeekable)?,
                whence,
            ))? as u64)
        }
    }

    pub fn duplicate(&self) -> io::Result<File> {
        unsupported()
    }

    pub fn set_permissions(&self, _perm: FilePermissions) -> io::Result<()> {
        unsupported()
    }

    pub fn set_times(&self, _times: FileTimes) -> io::Result<()> {
        unsupported()
    }

    pub fn lock(&self) -> io::Result<()> {
        unsupported()
    }

    pub fn lock_shared(&self) -> io::Result<()> {
        unsupported()
    }

    pub fn try_lock(&self) -> Result<(), TryLockError> {
        Err(TryLockError::Error(unsupported_err()))
    }

    pub fn try_lock_shared(&self) -> Result<(), TryLockError> {
        Err(TryLockError::Error(unsupported_err()))
    }

    pub fn unlock(&self) -> io::Result<()> {
        unsupported()
    }

    pub fn size(&self) -> Option<io::Result<u64>> {
        None
    }

    pub fn tell(&self) -> io::Result<u64> {
        self.seek(SeekFrom::Current(0))
    }
}

impl fmt::Debug for File {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SFSFile").field("fd", &self.as_raw_fd()).finish()
    }
}

pub fn copy(from: &Path, to: &Path) -> io::Result<u64> {
    use crate::fs::OpenOptions;

    let mut from = OpenOptions::new().read(true).open(from)?;
    let mut to = OpenOptions::new().write(true).truncate(true).create_new(true).open(to)?;

    io::copy(&mut from, &mut to)
}

pub fn unlink(path: &Path) -> io::Result<()> {
    run_path_with_cstr(path, &File::unlink_c)
}

pub fn rename(old: &Path, new: &Path) -> io::Result<()> {
    _ = copy(old, new)?;
    unlink(old)
}

pub fn stat(p: &Path) -> io::Result<FileAttr> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    File::open(p, &opts)?.file_attr()
}

pub fn lstat(p: &Path) -> io::Result<FileAttr> {
    // There's no symlink support for SFS
    stat(p)
}

pub fn exists(path: &Path) -> io::Result<bool> {
    match stat(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}
