//! A `#![no_std]` 2 MiB THP slab and segment memory allocator tailored to `rustc` and LLVM.
//!
//! Exports both `Sigmalloc` (`#[global_allocator]`) and the 16-symbol C `malloc` ABI so
//! `librustc_driver.so`, `libLLVM.so`, `libc.so`, and in-process `proc-macro` dylibs share one
//! unified heap.

#![no_std]
#![warn(missing_docs)]
#![cfg_attr(
    all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
    feature(
        thread_local,
        explicit_tail_calls,
        rust_cold_cc,
        hint_prefetch,
        likely_unlikely,
        sync_unsafe_cell
    )
)]
#![cfg_attr(all(target_os = "linux", target_arch = "aarch64"), feature(portable_simd))]
#![cfg_attr(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64"),
        any(feature = "c-api", feature = "test-prefix")
    ),
    feature(fn_align)
)]
#![cfg_attr(
    all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
    expect(
        incomplete_features,
        reason = "sigmalloc uses explicit_tail_calls to guarantee zero-frame tail jumps to cold slow paths"
    )
)]

#[cfg(all(
    any(feature = "c-api", feature = "test-prefix"),
    not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))
))]
compile_error!("sigmalloc currently targets 64-bit Linux (x86_64 and aarch64)");

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod c_api;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod classes;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod large;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod os;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod segment;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod simd;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod slab;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod stats;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tbin;

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use imp::*;
