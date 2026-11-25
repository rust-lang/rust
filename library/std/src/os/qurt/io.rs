//! QuRT-specific I/O functionality.
//!
//! QuRT supports Unix-like file descriptors through its POSIX compatibility layer.

#![unstable(feature = "qurt_ext", issue = "166575")]

pub use crate::os::fd::*;
