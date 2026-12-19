//! PlayStation 3-specific extensions to primitives in the [`std::ffi`] module.

#![unstable(feature = "ps3_ext", issue = "none")]

use crate::ffi::{OsStr, OsString};
use crate::macros::rustdoc_skip_body;
use crate::mem;
use crate::sys::os_str::Buf;
use crate::sys::{AsInner, FromInner, IntoInner};

/// PlayStation 3-specific extensions to [`OsString`].
pub impl(self) trait OsStringExt {
    /// Creates an [`OsString`] from a byte vector.
    fn from_vec(vec: Vec<u8>) -> Self;

    /// Yields the underlying byte vector of this [`OsString`].
    fn into_vec(self) -> Vec<u8>;
}

impl OsStringExt for OsString {
    #[inline]
    fn from_vec(vec: Vec<u8>) -> OsString {
        FromInner::from_inner(Buf { inner: vec })
    }

    #[inline]
    #[rustdoc_skip_body]
    fn into_vec(self) -> Vec<u8> {
        self.into_inner().inner
    }
}

/// PlayStation 3-specific extensions to [`OsStr`].
pub impl(self) trait OsStrExt {
    /// Creates an [`OsStr`] from a byte slice.
    fn from_bytes(slice: &[u8]) -> &Self;

    /// Gets the underlying byte view of the [`OsStr`] slice.
    fn as_bytes(&self) -> &[u8];
}

impl OsStrExt for OsStr {
    #[inline]
    fn from_bytes(slice: &[u8]) -> &OsStr {
        // SAFETY: PS3 `OsStr` is a transparent wrapper around `[u8]`.
        unsafe { mem::transmute(slice) }
    }

    #[inline]
    #[rustdoc_skip_body]
    fn as_bytes(&self) -> &[u8] {
        &self.as_inner().inner
    }
}
