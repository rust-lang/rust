//! QuRT-specific definitions.

#![unstable(feature = "qurt_ext", issue = "166575")]

pub mod ffi;
pub mod fs;
pub mod io;
pub mod raw;

/// A prelude for conveniently writing platform-specific code.
///
/// Includes all extension traits, and some important type definitions.
pub mod prelude {
    #[doc(no_inline)]
    pub use super::ffi::{OsStrExt, OsStringExt};
    #[doc(no_inline)]
    pub use super::fs::MetadataExt;
}
