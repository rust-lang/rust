//! This is a fairly simple unpacked error representation that's used on
//! non-64bit targets, where the packed 64 bit representation wouldn't work, and
//! would have no benefit.

use super::{Custom, CustomOwner, ErrorData, ErrorKind, RawOsError, SimpleMessage};
use crate::mem::ManuallyDrop;

type Inner = ErrorData<CustomOwner>;

pub(super) struct Repr(ManuallyDrop<Inner>);
impl Drop for Repr {
    // See repr_bitpacked.rs for more information on the inlining strategy
    // that is being used here.
    #[inline]
    fn drop(&mut self) {
        #[inline(never)]
        #[cold]
        fn drop_custom(_: CustomOwner) {}

        // SAFETY: we are being dropped
        if let Inner::Custom(custom) = unsafe { ManuallyDrop::take(&mut self.0) } {
            drop_custom(custom);
        }
    }
}

impl Repr {
    #[inline]
    pub(super) fn new_custom(b: CustomOwner) -> Self {
        Self(ManuallyDrop::new(Inner::Custom(b)))
    }
    #[inline]
    pub(super) fn new_os(code: RawOsError) -> Self {
        Self(ManuallyDrop::new(Inner::Os(code)))
    }
    #[inline]
    pub(super) fn new_simple(kind: ErrorKind) -> Self {
        Self(ManuallyDrop::new(Inner::Simple(kind)))
    }
    #[inline]
    pub(super) const fn new_simple_message(m: &'static SimpleMessage) -> Self {
        Self(ManuallyDrop::new(Inner::SimpleMessage(m)))
    }
    #[inline]
    pub(super) fn into_data(self) -> ErrorData<CustomOwner> {
        let mut slf = ManuallyDrop::new(self);
        // SAFETY: slf is not dropped
        unsafe { ManuallyDrop::take(&mut slf.0) }
    }
    #[inline]
    pub(super) fn data(&self) -> ErrorData<&Custom> {
        match &*self.0 {
            Inner::Os(c) => ErrorData::Os(*c),
            Inner::Simple(k) => ErrorData::Simple(*k),
            Inner::SimpleMessage(m) => ErrorData::SimpleMessage(*m),
            Inner::Custom(m) => ErrorData::Custom(m.custom_ref()),
        }
    }
    #[inline]
    pub(super) fn data_mut(&mut self) -> ErrorData<&mut Custom> {
        match &mut *self.0 {
            Inner::Os(c) => ErrorData::Os(*c),
            Inner::Simple(k) => ErrorData::Simple(*k),
            Inner::SimpleMessage(m) => ErrorData::SimpleMessage(*m),
            Inner::Custom(m) => ErrorData::Custom(m.custom_mut()),
        }
    }
}
