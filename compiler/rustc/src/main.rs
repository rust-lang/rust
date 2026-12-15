// We need this feature as it changes `dylib` linking behavior and allows us to link to `rustc_driver`.
#![feature(rustc_private)]

use std::process::ExitCode;

// A note about jemalloc: rustc uses jemalloc when built for CI and
// distribution. The obvious way to do this is with the `#[global_allocator]`
// mechanism. However, that would not affect LLVM's C / C++ allocations and we also want
// to use a single allocator in the process to reduce memory usage.
//
// Instead, we use a lower-level mechanism, namely the
// `"override_allocator_on_supported_platforms"` Cargo feature of jemalloc-sys.
//
// This makes jemalloc-sys override the libc/system allocator's implementation
// of `malloc`, `free`, etc.. This means that Rust's `System` allocator, which
// calls `libc::malloc()` et al., is actually calling into jemalloc.
//
// This override happens for the entire process, ensuring that there's no mixup
// of C allocators across dylibs / binaries, notably the rustc <-> llvm boundary.
//
// A consequence of not using `GlobalAlloc` (and the `tikv-jemallocator` crate
// provides an impl of that trait, which is called `Jemalloc`) is that we
// cannot use the sized deallocation APIs (`sdallocx`) that jemalloc provides.
// It's unclear how much performance is lost because of this.
//
// NOTE: if you are reading this comment because you want to set a custom `global_allocator` for
// benchmarking, consider using the benchmarks in the `rustc-perf` collector suite instead:
// https://github.com/rust-lang/rustc-perf/blob/master/collector/README.md#profiling
//
// NOTE: if you are reading this comment because you want to replace jemalloc with another allocator
// to compare their performance, see
// https://github.com/rust-lang/rust/commit/b90cfc887c31c3e7a9e6d462e2464db1fe506175#diff-43914724af6e464c1da2171e4a9b6c7e607d5bc1203fa95c0ab85be4122605ef
// for an example of how to do so.
rustc_driver::override_c_allocator_in_binary!();

#[cfg(feature = "jemalloc")]
mod jemalloc_hooks {
    pub(super) fn clear_accumulated_thread_memory() {
        use core::ptr;

        use tikv_jemalloc_ctl::{Access, AsName, Mib};

        thread_local! {
            static TCACHE_FLUSH: Mib<[usize; 3]> = b"thread.tcache.flush\0".name().mib().expect("valid mib");
            static THREAD_ARENA: Mib<[usize; 2]> = b"thread.arena\0".name().mib().expect("valid mib");
            static ARENA_PURGE: Mib<[usize; 3]> = b"arena.0.purge\0".name().mib().expect("valid mib");
        }

        assert_eq!(
            TCACHE_FLUSH.with(|mib| unsafe {
                tikv_jemalloc_sys::mallctlbymib(
                    mib.as_ref().as_ptr(),
                    mib.as_ref().len(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            }),
            0
        );

        let arena_index: u32 =
            THREAD_ARENA.with(|mib| mib.read()).expect("failed to read arena index");
        let mut arena_purge_mib = ARENA_PURGE.with(|mib| *mib);
        arena_purge_mib[1] = arena_index as usize;

        assert_eq!(
            unsafe {
                tikv_jemalloc_sys::mallctlbymib(
                    arena_purge_mib.as_ref().as_ptr(),
                    arena_purge_mib.as_ref().len(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            },
            0
        );
    }
}

fn main() -> ExitCode {
    #[cfg(feature = "jemalloc")]
    {
        rustc_driver::JEMALLOC_THREAD_HOOK
            .set(jemalloc_hooks::clear_accumulated_thread_memory)
            .expect("set once on startup");
    }
    rustc_driver::main()
}
