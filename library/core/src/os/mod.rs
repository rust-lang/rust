//! OS-specific functionality.
#![unstable(feature = "core_os", issue = "none")]
#![allow(missing_docs)]

#[cfg(all(
    doc,
    any(
        all(target_family = "wasm", not(target_os = "wasi")),
        all(target_vendor = "fortanix", target_env = "sgx")
    )
))]
#[unstable(issue = "none", feature = "std_internals")]
pub mod darwin {}

// darwin
#[cfg(not(all(
    doc,
    any(
        all(target_family = "wasm", not(target_os = "wasi")),
        all(target_vendor = "fortanix", target_env = "sgx")
    )
)))]
#[cfg(any(target_vendor = "apple", doc))]
pub mod darwin;

#[cfg(any(target_family = "windows", doc))]
pub mod windows;

#[cfg(all(unix, target_arch = "x86_64"))]
#[lang = "crash_impl"]
#[rustc_nounwind]
#[inline(always)]
fn crash_impl() {
    // SAFETY: only for perf run
    unsafe { crate::arch::asm!("ud2", options(noreturn, nostack)) }
}

#[cfg(all(unix, target_arch = "aarch64"))]
#[lang = "crash_impl"]
#[rustc_nounwind]
#[inline(always)]
fn crash_impl() {
    // SAFETY: only for perf run
    unsafe { crate::arch::asm!("brk 0x1", options(noreturn, nostack)) }
}
