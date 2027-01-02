//! PlayStation 3 (CellOS)-specific definitions.

#![unstable(feature = "ps3_ext", issue = "none")]
#![doc(cfg(target_os = "ps3"))]
#![forbid(unsafe_op_in_unsafe_fn)]

pub mod ffi;

/// A prelude for conveniently writing platform-specific code.
///
/// Includes all extension traits, and some important type definitions.
pub mod prelude {
    #[doc(no_inline)]
    pub use super::ffi::{OsStrExt, OsStringExt};
}
