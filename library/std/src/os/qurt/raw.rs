//! QuRT-specific raw type definitions.

#![unstable(feature = "qurt_ext", issue = "166575")]

use core::ffi::c_long;

pub type dev_t = u64;
pub type ino_t = u64;
pub type mode_t = u32;
pub type nlink_t = u32;
pub type off_t = c_long;
pub type time_t = c_long;

pub type pthread_t = libc::pthread_t;
