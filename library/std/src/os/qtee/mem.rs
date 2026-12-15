//! Used to relocated ELF images to establish the base.
//!
//! This is really helpful when we want to print non-ASLR
//! stack traces for usability and security. This avoids
//! leaking ASLR entropy etc.

unsafe extern "C" {
    #[link_name = "text_section_base"]
    static executable_base: u8;
}

#[stable(feature = "rust1", since = "1.0.0")]
#[inline(always)]
/// Returns the base address of the loaded ELF image.
///
/// # Safety
/// This function leaks ASLR relocation, don't use this
/// outside of TA code. Passing this value outside the
/// current TA is unsafe!
pub fn image_base() -> *const crate::ffi::c_void {
    (&raw const executable_base).cast()
}
