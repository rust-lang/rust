use crate::ffi::{CStr, OsString};
use crate::fs::TryLockError;
use crate::io::{self, BorrowedCursor, IoSlice, IoSliceMut, SeekFrom};
use crate::path::{Path, PathBuf};
use crate::sync::Arc;
pub use crate::sys::fs::common::{copy, remove_dir_all};
use crate::sys::helpers::run_path_with_cstr;
use crate::sys::time::{SystemTime, UNIX_EPOCH};
use crate::sys::{unsupported, unsupported_err};
use crate::time::Duration;
use crate::{fmt, ptr};

#[expect(dead_code)]
#[path = "unsupported.rs"]
mod unsupported_fs;
pub use unsupported_fs::{
    Dir, ExtraHomeDirs, ExtraMediaDirs, canonicalize, link, readlink, rename_noreplace, symlink,
};

fn cvt(ret: i32) -> io::Result<()> {
    if ret == ps3_sys::error::CELL_OK { Ok(()) } else { Err(io::Error::from_raw_os_error(ret)) }
}

fn with_c_path<T>(path: &Path, f: impl Fn(&CStr) -> io::Result<T>) -> io::Result<T> {
    run_path_with_cstr(path, &f)
}

fn system_time_from_secs(secs: i64) -> io::Result<SystemTime> {
    if secs >= 0 {
        UNIX_EPOCH
            .checked_add_duration(&Duration::from_secs(secs as u64))
            .ok_or_else(|| io::const_error!(io::ErrorKind::InvalidData, "timestamp overflow"))
    } else {
        UNIX_EPOCH
            .checked_sub_duration(&Duration::from_secs(secs.unsigned_abs()))
            .ok_or_else(|| io::const_error!(io::ErrorKind::InvalidData, "timestamp underflow"))
    }
}

struct FileDesc {
    fd: i32,
}

impl Drop for FileDesc {
    fn drop(&mut self) {
        let _ = unsafe { ps3_sys::fs::sys_fs_close(self.fd) };
    }
}

pub struct File {
    inner: Arc<FileDesc>,
}

impl fmt::Debug for File {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("File").field("fd", &self.inner.fd).finish()
    }
}

#[derive(Clone)]
pub struct FileAttr {
    stat: ps3_sys::fs::CellFsStat,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct FileTimes {
    accessed: Option<SystemTime>,
    modified: Option<SystemTime>,
}

impl FileTimes {
    pub fn set_accessed(&mut self, t: SystemTime) {
        self.accessed = Some(t);
    }

    pub fn set_modified(&mut self, t: SystemTime) {
        self.modified = Some(t);
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FilePermissions {
    mode: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FileType {
    mode: u32,
}

#[derive(Clone, Debug)]
pub struct OpenOptions {
    read: bool,
    write: bool,
    append: bool,
    truncate: bool,
    create: bool,
    create_new: bool,
    pub(super) nofollow: bool,
}

#[derive(Debug)]
pub struct DirBuilder {}

pub struct ReadDir {
    fd: i32,
    root: Arc<PathBuf>,
}

impl Drop for ReadDir {
    fn drop(&mut self) {
        let _ = unsafe { ps3_sys::fs::sys_fs_closedir(self.fd) };
    }
}

impl fmt::Debug for ReadDir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ReadDir").field(&*self.root).finish()
    }
}

pub struct DirEntry {
    root: Arc<PathBuf>,
    name: OsString,
    d_type: u8,
}

impl FileAttr {
    pub fn size(&self) -> u64 {
        self.stat.st_size
    }

    pub fn perm(&self) -> FilePermissions {
        FilePermissions { mode: self.stat.st_mode }
    }

    pub fn file_type(&self) -> FileType {
        FileType { mode: self.stat.st_mode & ps3_sys::fs::CELL_FS_S_IFMT }
    }

    pub fn modified(&self) -> io::Result<SystemTime> {
        system_time_from_secs(self.stat.st_mtime)
    }

    pub fn accessed(&self) -> io::Result<SystemTime> {
        system_time_from_secs(self.stat.st_atime)
    }

    pub fn created(&self) -> io::Result<SystemTime> {
        unsupported()
    }
}

impl FilePermissions {
    pub fn readonly(&self) -> bool {
        (self.mode & 0o222) == 0
    }

    pub fn set_readonly(&mut self, readonly: bool) {
        if readonly {
            self.mode &= !0o222;
        } else {
            self.mode |= 0o222;
        }
    }
}

impl FileType {
    pub fn is_dir(&self) -> bool {
        self.mode == ps3_sys::fs::CELL_FS_S_IFDIR
    }

    pub fn is_file(&self) -> bool {
        self.mode == ps3_sys::fs::CELL_FS_S_IFREG
    }

    pub fn is_symlink(&self) -> bool {
        self.mode == ps3_sys::fs::CELL_FS_S_IFLNK
    }
}

impl ReadDir {
    pub fn dir(&self) -> io::Result<Dir> {
        unsupported()
    }
}

impl Iterator for ReadDir {
    type Item = io::Result<DirEntry>;

    fn next(&mut self) -> Option<io::Result<DirEntry>> {
        loop {
            let mut dirent = ps3_sys::fs::CellFsDirent::default();
            let mut nread: u64 = 0;
            let ret = unsafe { ps3_sys::fs::sys_fs_readdir(self.fd, &mut dirent, &mut nread) };

            if ret != ps3_sys::error::CELL_OK {
                return Some(Err(io::Error::from_raw_os_error(ret)));
            }

            if nread == 0 || dirent.d_namlen == 0 {
                return None;
            }

            let len = usize::from(dirent.d_namlen).min(dirent.d_name.len());
            let name_bytes = &dirent.d_name[..len];
            if name_bytes == b"." || name_bytes == b".." {
                continue;
            }

            // SAFETY: PS3 uses byte-backed OsString (sys/os_str/bytes.rs).
            let name = unsafe { OsString::from_encoded_bytes_unchecked(name_bytes.to_vec()) };
            return Some(Ok(DirEntry {
                root: Arc::clone(&self.root),
                name,
                d_type: dirent.d_type,
            }));
        }
    }
}

impl DirEntry {
    pub fn path(&self) -> PathBuf {
        self.root.join(&self.name)
    }

    pub fn file_name(&self) -> OsString {
        self.name.clone()
    }

    pub fn metadata(&self) -> io::Result<FileAttr> {
        stat(&self.path())
    }

    pub fn file_type(&self) -> io::Result<FileType> {
        match self.d_type {
            ps3_sys::fs::CELL_FS_TYPE_DIRECTORY => {
                Ok(FileType { mode: ps3_sys::fs::CELL_FS_S_IFDIR })
            }
            ps3_sys::fs::CELL_FS_TYPE_REGULAR => {
                Ok(FileType { mode: ps3_sys::fs::CELL_FS_S_IFREG })
            }
            ps3_sys::fs::CELL_FS_TYPE_SYMLINK => {
                Ok(FileType { mode: ps3_sys::fs::CELL_FS_S_IFLNK })
            }
            _ => self.metadata().map(|m| m.file_type()),
        }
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
    }
    pub fn create_new(&mut self, create_new: bool) {
        self.create_new = create_new;
    }
    pub fn nofollow(&mut self, nofollow: bool) {
        self.nofollow = nofollow;
    }

    fn access_mode(&self) -> io::Result<i32> {
        match (self.read, self.write, self.append) {
            (true, false, false) => Ok(ps3_sys::fs::CELL_FS_O_RDONLY),
            (false, true, false) => Ok(ps3_sys::fs::CELL_FS_O_WRONLY),
            (true, true, false) => Ok(ps3_sys::fs::CELL_FS_O_RDWR),
            (false, _, true) => Ok(ps3_sys::fs::CELL_FS_O_WRONLY | ps3_sys::fs::CELL_FS_O_APPEND),
            (true, _, true) => Ok(ps3_sys::fs::CELL_FS_O_RDWR | ps3_sys::fs::CELL_FS_O_APPEND),
            (false, false, false) => Err(io::Error::from_raw_os_error(ps3_sys::error::CELL_EINVAL)),
        }
    }

    fn creation_mode(&self) -> io::Result<i32> {
        match (self.write, self.append) {
            (true, false) => {}
            (false, false) => {
                if self.truncate || self.create || self.create_new {
                    return Err(io::Error::from_raw_os_error(ps3_sys::error::CELL_EINVAL));
                }
            }
            (_, true) => {
                if self.truncate && !self.create_new {
                    return Err(io::Error::from_raw_os_error(ps3_sys::error::CELL_EINVAL));
                }
            }
        }

        Ok(match (self.create, self.truncate, self.create_new) {
            (false, false, false) => 0,
            (true, false, false) => ps3_sys::fs::CELL_FS_O_CREAT,
            (false, true, false) => ps3_sys::fs::CELL_FS_O_TRUNC,
            (true, true, false) => ps3_sys::fs::CELL_FS_O_CREAT | ps3_sys::fs::CELL_FS_O_TRUNC,
            (_, _, true) => ps3_sys::fs::CELL_FS_O_CREAT | ps3_sys::fs::CELL_FS_O_EXCL,
        })
    }
}

impl File {
    pub fn open(path: &Path, opts: &OpenOptions) -> io::Result<File> {
        let flags = opts.access_mode()? | opts.creation_mode()?;
        let fd = with_c_path(path, |c_path| {
            let mut fd: i32 = -1;
            cvt(unsafe {
                ps3_sys::fs::sys_fs_open(
                    c_path.as_ptr().cast::<u8>(),
                    flags,
                    &mut fd,
                    0o666,
                    ptr::null(),
                    0,
                )
            })?;
            Ok(fd)
        })?;
        Ok(File { inner: Arc::new(FileDesc { fd }) })
    }

    pub fn file_attr(&self) -> io::Result<FileAttr> {
        let mut sb = ps3_sys::fs::CellFsStat::default();
        cvt(unsafe { ps3_sys::fs::sys_fs_fstat(self.inner.fd, &mut sb) })?;
        Ok(FileAttr { stat: sb })
    }

    pub fn fsync(&self) -> io::Result<()> {
        cvt(unsafe { ps3_sys::fs::sys_fs_fsync(self.inner.fd) })
    }

    pub fn datasync(&self) -> io::Result<()> {
        self.fsync()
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

    pub fn truncate(&self, size: u64) -> io::Result<()> {
        cvt(unsafe { ps3_sys::fs::sys_fs_ftruncate(self.inner.fd, size) })
    }

    pub fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let mut nread: u64 = 0;
        cvt(unsafe {
            ps3_sys::fs::sys_fs_read(
                self.inner.fd,
                buf.as_mut_ptr().cast(),
                buf.len() as u64,
                &mut nread,
            )
        })?;
        Ok(nread as usize)
    }

    pub fn read_vectored(&self, bufs: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        io::default_read_vectored(|b| self.read(b), bufs)
    }

    pub fn is_read_vectored(&self) -> bool {
        false
    }

    pub fn read_buf(&self, mut cursor: BorrowedCursor<'_, u8>) -> io::Result<()> {
        if cursor.capacity() == 0 {
            return Ok(());
        }

        let mut nread: u64 = 0;
        let ret = unsafe {
            ps3_sys::fs::sys_fs_read(
                self.inner.fd,
                cursor.as_mut().as_mut_ptr().cast(),
                cursor.capacity() as u64,
                &mut nread,
            )
        };
        cvt(ret)?;
        unsafe {
            cursor.advance(nread as usize);
        }
        Ok(())
    }

    pub fn write(&self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let mut nwrite: u64 = 0;
        cvt(unsafe {
            ps3_sys::fs::sys_fs_write(
                self.inner.fd,
                buf.as_ptr().cast(),
                buf.len() as u64,
                &mut nwrite,
            )
        })?;
        Ok(nwrite as usize)
    }

    pub fn write_vectored(&self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        io::default_write_vectored(|b| self.write(b), bufs)
    }

    pub fn is_write_vectored(&self) -> bool {
        false
    }

    pub fn flush(&self) -> io::Result<()> {
        Ok(())
    }

    pub fn seek(&self, pos: SeekFrom) -> io::Result<u64> {
        let (whence, offset) = match pos {
            SeekFrom::Start(n) => {
                let off = i64::try_from(n)
                    .map_err(|_| io::Error::from_raw_os_error(ps3_sys::error::CELL_EINVAL))?;
                (ps3_sys::fs::CELL_FS_SEEK_SET, off)
            }
            SeekFrom::End(off) => (ps3_sys::fs::CELL_FS_SEEK_END, off),
            SeekFrom::Current(off) => (ps3_sys::fs::CELL_FS_SEEK_CUR, off),
        };
        let mut new_pos: u64 = 0;
        cvt(unsafe { ps3_sys::fs::sys_fs_lseek(self.inner.fd, offset, whence, &mut new_pos) })?;
        Ok(new_pos)
    }

    pub fn size(&self) -> Option<io::Result<u64>> {
        match self.file_attr() {
            Ok(attr) => Some(Ok(attr.size())),
            Err(e) => Some(Err(e)),
        }
    }

    pub fn tell(&self) -> io::Result<u64> {
        self.seek(SeekFrom::Current(0))
    }

    pub fn duplicate(&self) -> io::Result<File> {
        Ok(File { inner: Arc::clone(&self.inner) })
    }

    pub fn set_permissions(&self, _perm: FilePermissions) -> io::Result<()> {
        unsupported()
    }

    pub fn set_times(&self, _times: FileTimes) -> io::Result<()> {
        unsupported()
    }
}

impl DirBuilder {
    pub fn new() -> DirBuilder {
        DirBuilder {}
    }

    pub fn mkdir(&self, p: &Path) -> io::Result<()> {
        with_c_path(p, |c_path| {
            cvt(unsafe { ps3_sys::fs::sys_fs_mkdir(c_path.as_ptr().cast::<u8>(), 0o777) })
        })
    }
}

pub fn readdir(p: &Path) -> io::Result<ReadDir> {
    let fd = with_c_path(p, |c_path| {
        let mut fd: i32 = -1;
        cvt(unsafe { ps3_sys::fs::sys_fs_opendir(c_path.as_ptr().cast::<u8>(), &mut fd) })?;
        Ok(fd)
    })?;
    Ok(ReadDir { fd, root: Arc::new(p.to_path_buf()) })
}

pub fn unlink(p: &Path) -> io::Result<()> {
    with_c_path(p, |c_path| {
        cvt(unsafe { ps3_sys::fs::sys_fs_unlink(c_path.as_ptr().cast::<u8>()) })
    })
}

pub fn rename(old: &Path, new: &Path) -> io::Result<()> {
    with_c_path(old, |c_old| {
        with_c_path(new, |c_new| {
            cvt(unsafe {
                ps3_sys::fs::sys_fs_rename(c_old.as_ptr().cast::<u8>(), c_new.as_ptr().cast::<u8>())
            })
        })
    })
}

fn system_time_to_secs(t: SystemTime) -> io::Result<i64> {
    match t.sub_time(&UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs())
            .map_err(|_| io::const_error!(io::ErrorKind::InvalidInput, "timestamp overflow")),
        Err(d) => i64::try_from(d.as_secs())
            .map(|s| -s)
            .map_err(|_| io::const_error!(io::ErrorKind::InvalidInput, "timestamp underflow")),
    }
}

pub fn set_perm(p: &Path, perm: FilePermissions) -> io::Result<()> {
    with_c_path(p, |c_path| {
        cvt(unsafe { ps3_sys::fs::sys_fs_chmod(c_path.as_ptr().cast::<u8>(), perm.mode as i32) })
    })
}

pub fn set_perm_nofollow(p: &Path, perm: FilePermissions) -> io::Result<()> {
    set_perm(p, perm)
}

pub fn set_times(p: &Path, times: FileTimes) -> io::Result<()> {
    let (actime, modtime) = match (times.accessed, times.modified) {
        (Some(a), Some(m)) => (system_time_to_secs(a)?, system_time_to_secs(m)?),
        (a, m) => {
            let current = stat(p)?;
            let actime = match a {
                Some(t) => system_time_to_secs(t)?,
                None => current.stat.st_atime,
            };
            let modtime = match m {
                Some(t) => system_time_to_secs(t)?,
                None => current.stat.st_mtime,
            };
            (actime, modtime)
        }
    };
    let utimbuf = ps3_sys::fs::CellFsUtimbuf { actime, modtime };
    with_c_path(p, |c_path| {
        cvt(unsafe { ps3_sys::fs::sys_fs_utime(c_path.as_ptr().cast::<u8>(), &utimbuf) })
    })
}

pub fn set_times_nofollow(p: &Path, times: FileTimes) -> io::Result<()> {
    set_times(p, times)
}

pub fn rmdir(p: &Path) -> io::Result<()> {
    with_c_path(p, |c_path| cvt(unsafe { ps3_sys::fs::sys_fs_rmdir(c_path.as_ptr().cast::<u8>()) }))
}

pub fn exists(path: &Path) -> io::Result<bool> {
    match stat(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

pub fn stat(p: &Path) -> io::Result<FileAttr> {
    let sb = with_c_path(p, |c_path| {
        let mut sb = ps3_sys::fs::CellFsStat::default();
        cvt(unsafe { ps3_sys::fs::sys_fs_stat(c_path.as_ptr().cast::<u8>(), &mut sb) })?;
        Ok(sb)
    })?;
    Ok(FileAttr { stat: sb })
}

pub fn lstat(p: &Path) -> io::Result<FileAttr> {
    stat(p)
}
