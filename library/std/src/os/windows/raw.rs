//! Windows-specific primitives.

#![stable(feature = "raw_ext", since = "1.1.0")]

use crate::os::raw::c_void;

#[stable(feature = "raw_ext", since = "1.1.0")]
pub type HANDLE = *mut c_void;

#[stable(feature = "raw_ext", since = "1.1.0")]
pub type SOCKET = cfg_select! {
    target_pointer_width = "32" => u32,
    target_pointer_width = "64" => u64,
};
