use crate::ffi::OsString;
use crate::hash::Hash;
use crate::path::{Path, PathBuf};
pub use crate::sys::fs::common::{Dir, ExtraHomeDirs, ExtraMediaDirs};
use crate::sys::time::SystemTime;
use crate::sys::unsupported;
use crate::{fmt, io};

mod sfs;
pub use sfs::*;

pub struct ReadDir(!);

pub struct DirEntry(!);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FileTimes {}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FilePermissions;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FileType;

#[derive(Debug)]
pub struct DirBuilder {}

impl FilePermissions {
    #[inline]
    pub fn readonly(&self) -> bool {
        false
    }
    pub fn set_readonly(&mut self, _readonly: bool) {}
}

impl FileTimes {
    pub fn set_accessed(&mut self, _t: SystemTime) {}
    pub fn set_modified(&mut self, _t: SystemTime) {}
}

impl FileType {
    #[inline]
    pub fn is_dir(&self) -> bool {
        false
    }

    #[inline]
    pub fn is_file(&self) -> bool {
        true
    }

    #[inline]
    pub fn is_symlink(&self) -> bool {
        false
    }
}

impl ReadDir {
    pub fn dir(&self) -> io::Result<Dir> {
        self.0
    }
}

impl fmt::Debug for ReadDir {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0
    }
}

impl Iterator for ReadDir {
    type Item = io::Result<DirEntry>;

    fn next(&mut self) -> Option<io::Result<DirEntry>> {
        self.0
    }
}

impl DirEntry {
    pub fn path(&self) -> PathBuf {
        self.0
    }

    pub fn file_name(&self) -> OsString {
        self.0
    }

    pub fn metadata(&self) -> io::Result<FileAttr> {
        self.0
    }

    pub fn file_type(&self) -> io::Result<FileType> {
        self.0
    }
}

impl DirBuilder {
    pub fn new() -> DirBuilder {
        DirBuilder {}
    }

    pub fn mkdir(&self, _p: &Path) -> io::Result<()> {
        unsupported()
    }
}

pub fn readdir(_p: &Path) -> io::Result<ReadDir> {
    unsupported()
}

pub fn set_perm(_p: &Path, _perm: FilePermissions) -> io::Result<()> {
    unsupported()
}

pub fn set_perm_nofollow(_p: &Path, _perm: FilePermissions) -> io::Result<()> {
    unsupported()
}

pub fn rename_noreplace(_old: &Path, _new: &Path) -> io::Result<()> {
    unsupported()
}

pub fn rmdir(_p: &Path) -> io::Result<()> {
    unsupported()
}

pub fn remove_dir_all(_path: &Path) -> io::Result<()> {
    unsupported()
}

pub fn readlink(_p: &Path) -> io::Result<PathBuf> {
    unsupported()
}

pub fn symlink(_original: &Path, _link: &Path) -> io::Result<()> {
    unsupported()
}

pub fn link(_src: &Path, _dst: &Path) -> io::Result<()> {
    unsupported()
}

pub fn canonicalize(_p: &Path) -> io::Result<PathBuf> {
    unsupported()
}

pub fn set_times(_p: &Path, _times: FileTimes) -> io::Result<()> {
    unsupported()
}

pub fn set_times_nofollow(_p: &Path, _times: FileTimes) -> io::Result<()> {
    unsupported()
}
