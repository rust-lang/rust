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

/// Default options for the bundled jemalloc (see `opt.*` in jemalloc(3)). jemalloc reads the
/// `malloc_conf` symbol at startup; the `MALLOC_CONF` environment variable still overrides it.
/// (`MALLOC_CONF=confirm_conf:true` makes jemalloc print the options it picked up.)
///
/// rustc is a short-lived process that makes millions of small allocations, mostly on one
/// thread. By default jemalloc keeps few cached objects per size class in each thread's cache
/// and periodically flushes the cache ("tcache GC"), only to refill it from the arena moments
/// later. Here we keep more objects cached and make the GC rare:
///
/// - `tcache_gc_incr_bytes:1073741824`: run the tcache GC after every 1 GiB allocated (the
///   default is every 64 KiB).
/// - `lg_tcache_nslots_mul:3` (default 1) and `tcache_nslots_small_max:2000` (default 200):
///   allow more cached objects per small size class.
///
/// Linux only: that is where jemalloc replaces the system allocator under its unprefixed name,
/// so this symbol is the one it reads.
#[cfg(all(feature = "jemalloc", target_os = "linux"))]
mod jemalloc_conf {
    #[repr(transparent)]
    pub(super) struct Conf(*const std::ffi::c_char);
    // SAFETY: the pointer refers to an immutable, `'static`, NUL-terminated string.
    unsafe impl Sync for Conf {}

    #[used]
    #[unsafe(export_name = "malloc_conf")]
    pub(super) static MALLOC_CONF: Conf = Conf(
        c"tcache_gc_incr_bytes:1073741824,lg_tcache_nslots_mul:3,tcache_nslots_small_max:2000"
            .as_ptr(),
    );
}

fn main() -> ExitCode {
    rustc_driver::main()
}
