//! QuRT-specific extension to the primitives in the [`std::ffi`] module.
//!
//! [`std::ffi`]: crate::ffi

#![unstable(feature = "qurt_ext", issue = "166575")]

#[path = "../unix/ffi/os_str.rs"]
mod os_str;

pub use self::os_str::{OsStrExt, OsStringExt};
