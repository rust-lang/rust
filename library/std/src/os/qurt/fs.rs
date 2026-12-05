//! QuRT-specific extensions to primitives in the [`std::fs`] module.
//!
//! [`std::fs`]: crate::fs

#![unstable(feature = "qurt_ext", issue = "166575")]

use crate::fs::Metadata;
use crate::sys::AsInner;

/// OS-specific extensions to [`fs::Metadata`].
///
/// [`fs::Metadata`]: crate::fs::Metadata
///
/// QuRT's `stat` has no ownership, block or sub-second fields; the accessors
/// for those always return 0.
pub trait MetadataExt {
    fn st_dev(&self) -> u64;
    fn st_ino(&self) -> u64;
    fn st_mode(&self) -> u32;
    fn st_nlink(&self) -> u64;
    /// Returns 0 on QuRT (user ownership not supported).
    fn st_uid(&self) -> u32;
    /// Returns 0 on QuRT (group ownership not supported).
    fn st_gid(&self) -> u32;
    fn st_rdev(&self) -> u64;
    fn st_size(&self) -> u64;
    fn st_atime(&self) -> i64;
    /// Returns 0 on QuRT (nanosecond precision not supported).
    fn st_atime_nsec(&self) -> i64;
    fn st_mtime(&self) -> i64;
    /// Returns 0 on QuRT (nanosecond precision not supported).
    fn st_mtime_nsec(&self) -> i64;
    fn st_ctime(&self) -> i64;
    /// Returns 0 on QuRT (nanosecond precision not supported).
    fn st_ctime_nsec(&self) -> i64;
    /// Returns 0 on QuRT (block size not tracked).
    fn st_blksize(&self) -> u64;
    /// Returns 0 on QuRT (block count not tracked).
    fn st_blocks(&self) -> u64;
}

impl MetadataExt for Metadata {
    fn st_dev(&self) -> u64 {
        self.as_inner().as_inner().st_dev as u64
    }
    fn st_ino(&self) -> u64 {
        self.as_inner().as_inner().st_ino as u64
    }
    fn st_mode(&self) -> u32 {
        self.as_inner().as_inner().st_mode as u32
    }
    fn st_nlink(&self) -> u64 {
        self.as_inner().as_inner().st_nlink as u64
    }
    fn st_uid(&self) -> u32 {
        0
    }
    fn st_gid(&self) -> u32 {
        0
    }
    fn st_rdev(&self) -> u64 {
        self.as_inner().as_inner().st_rdev as u64
    }
    fn st_size(&self) -> u64 {
        self.as_inner().as_inner().st_size as u64
    }
    fn st_atime(&self) -> i64 {
        self.as_inner().as_inner().st_atime as i64
    }
    fn st_atime_nsec(&self) -> i64 {
        0
    }
    fn st_mtime(&self) -> i64 {
        self.as_inner().as_inner().st_mtime as i64
    }
    fn st_mtime_nsec(&self) -> i64 {
        0
    }
    fn st_ctime(&self) -> i64 {
        self.as_inner().as_inner().st_ctime as i64
    }
    fn st_ctime_nsec(&self) -> i64 {
        0
    }
    fn st_blksize(&self) -> u64 {
        0
    }
    fn st_blocks(&self) -> u64 {
        0
    }
}
