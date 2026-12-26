//! Behavioral and regression tests for `sigmalloc` (`GlobalAlloc` + C ABI).
#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    feature = "c-api",
    not(feature = "test-prefix")
))]

use std::alloc::{GlobalAlloc, Layout};
use std::ffi::c_void;
use std::io::Write;
use std::os::unix::process::ExitStatusExt;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;
use std::{ptr, thread};

#[global_allocator]
static ALLOC: sigmalloc::Sigmalloc = sigmalloc::Sigmalloc;

#[test]
fn overaligned_global_alloc_and_realloc_preserve_alignment_and_bytes() {
    for align in [32usize, 64, 128, 256, 512, 1024, 4096, 16_384, 32_768, 2 << 20] {
        let mut cur_size = (align / 2).max(17);
        let init_layout = Layout::from_size_align(cur_size, align).expect("valid initial layout");
        // SAFETY: `init_layout` has non-zero size.
        let mut cur_ptr = unsafe { ALLOC.alloc(init_layout) };
        assert!(!cur_ptr.is_null(), "allocation failed for align={align}");
        assert_eq!(
            cur_ptr.addr() & (align - 1),
            0,
            "initial pointer {cur_ptr:p} misaligned for align={align}"
        );

        // SAFETY: `cur_ptr` has `cur_size` writable bytes.
        unsafe {
            for idx in 0..cur_size {
                *cur_ptr.add(idx) = u8::try_from((idx * 37 + 11) & 0xFF).unwrap_or(0);
            }
        }

        let mut verified_prefix = cur_size;
        for new_size in [cur_size + 19, align * 3 + 7, 25] {
            let cur_layout =
                Layout::from_size_align(cur_size, align).expect("valid current layout");
            // SAFETY: `cur_ptr` was allocated with `cur_layout` and `new_size > 0`.
            let next_ptr = unsafe { ALLOC.realloc(cur_ptr, cur_layout, new_size) };
            assert!(!next_ptr.is_null(), "realloc failed for align={align} new_size={new_size}");
            assert_eq!(
                next_ptr.addr() & (align - 1),
                0,
                "reallocated pointer {next_ptr:p} lost alignment {align}"
            );

            verified_prefix = verified_prefix.min(new_size);
            // SAFETY: `next_ptr` preserves at least `verified_prefix` bytes from the initial stamp.
            unsafe {
                for idx in 0..verified_prefix {
                    let expected = u8::try_from((idx * 37 + 11) & 0xFF).unwrap_or(0);
                    assert_eq!(
                        *next_ptr.add(idx),
                        expected,
                        "byte mismatch at {idx} for align={align} new_size={new_size}"
                    );
                }
            }
            cur_ptr = next_ptr;
            cur_size = new_size;
        }

        let final_layout = Layout::from_size_align(cur_size, align).expect("valid final layout");
        // SAFETY: `cur_ptr` is live with `final_layout`.
        unsafe {
            ALLOC.dealloc(cur_ptr, final_layout);
        }
    }

    // Non-power-of-two `memalign` must round up to power-of-two per glibc semantics.
    // SAFETY: Valid `memalign` / `free` call.
    unsafe {
        let p_np2 = sigmalloc::memalign(48, 100);
        assert!(!p_np2.is_null() && p_np2.addr().is_multiple_of(64));
        sigmalloc::free(p_np2);
    }
}

#[test]
fn unified_2mib_medium_span_grows_in_place_and_transitions_to_large() {
    let mut guards = Vec::new();
    let mut blockers = Vec::new();
    let mut grew_in_place = false;

    for _ in 0..8 {
        // SAFETY: C ABI `malloc` / `realloc` / `malloc_usable_size` calls with valid sizes.
        unsafe {
            let p1 = sigmalloc::malloc(1 << 20);
            assert!(!p1.is_null());
            ptr::write_bytes(p1.cast::<u8>(), 0x5A, 1 << 20);
            let p2 = sigmalloc::realloc(p1, 2 << 20);
            assert!(!p2.is_null());
            assert_eq!(*p2.cast::<u8>(), 0x5A);
            assert_eq!(*p2.cast::<u8>().add((1 << 20) - 1), 0x5A);
            if p2 == p1 {
                grew_in_place = true;
            } else {
                // Hold a 1 MiB span in any partially occupied segment so the next 1 MiB request
                // lands at offset 0 of a fresh 64-slice segment where 1 MiB -> 2 MiB fits in place.
                let blk = sigmalloc::malloc(1 << 20);
                if !blk.is_null() {
                    blockers.push(blk);
                }
            }
            let p3 = sigmalloc::realloc(p2, 4 << 20);
            assert!(!p3.is_null());
            assert_eq!(*p3.cast::<u8>(), 0x5A);
            assert_eq!(*p3.cast::<u8>().add((1 << 20) - 1), 0x5A);
            assert!(sigmalloc::malloc_usable_size(p3) >= (4 << 20));
            guards.push(p3);
        }
        if grew_in_place {
            break;
        }
    }

    for ptr in guards.into_iter().chain(blockers) {
        // SAFETY: Each pointer in `guards` and `blockers` is a live allocation from `sigmalloc`.
        unsafe {
            sigmalloc::free(ptr);
        }
    }
    assert!(
        grew_in_place,
        "expected 1 MiB -> 2 MiB medium span at segment offset 0 to grow in place"
    );
}

#[test]
fn uncached_large_churn_sweeps_tombstones_without_unbounded_growth() {
    let sz = 18 << 20;
    for iter in 0..1_500u32 {
        let byte = u8::try_from(iter & 0xFF).unwrap_or(0);
        // SAFETY: `sz` is valid and `ptr` is checked non-null before use and freed once.
        unsafe {
            let ptr = sigmalloc::malloc(sz);
            assert!(!ptr.is_null(), "large alloc failed at iter {iter}");
            *ptr.cast::<u8>() = byte;
            *ptr.cast::<u8>().add(sz - 1) = byte ^ 0xFF;
            assert_eq!(sigmalloc::malloc_usable_size(ptr), sz);
            sigmalloc::free(ptr);
        }
    }
}

#[test]
fn segment_purge_and_calloc_zero_fill() {
    let span = 2 << 20;
    let mut blocks = Vec::with_capacity(48);
    for _ in 0..48 {
        // SAFETY: `malloc(span)` returns `span` writable bytes when non-null.
        unsafe {
            let ptr = sigmalloc::malloc(span);
            assert!(!ptr.is_null());
            ptr::write_bytes(ptr.cast::<u8>(), 0xCC, span);
            blocks.push(ptr);
        }
    }
    for ptr in blocks {
        // SAFETY: `ptr` is a live allocation.
        unsafe {
            sigmalloc::free(ptr);
        }
    }

    // Allocate 42 x 2 MiB (well above the `EMPTY_THP_CAP_LARGE` slack cap) so purged segments
    // MUST be reused and verified zero.
    let mut zero_blocks = Vec::with_capacity(42);
    for _ in 0..42 {
        // SAFETY: `calloc(1, span)` returns `span` zeroed readable bytes when non-null.
        unsafe {
            let zptr = sigmalloc::calloc(1, span);
            assert!(!zptr.is_null());
            let slice = core::slice::from_raw_parts(zptr.cast::<u8>(), span);
            assert!(
                slice.iter().all(|&b| b == 0),
                "non-zero byte found in calloc(2 MiB) after segment purge"
            );
            zero_blocks.push(zptr);
        }
    }
    for ptr in zero_blocks {
        // SAFETY: `ptr` is a live allocation.
        unsafe {
            sigmalloc::free(ptr);
        }
    }
}

#[test]
fn quiescent_live_thread_shard_is_harvested_by_workers() {
    #[derive(Clone, Copy)]
    struct SendPtr(*mut c_void);
    // SAFETY: Raw heap pointers are transferred across threads for remote deallocation testing.
    unsafe impl Send for SendPtr {}

    let (tx, rx) = std::sync::mpsc::channel::<Vec<SendPtr>>();
    let release = Arc::new(Barrier::new(2));
    let release_sleeper = Arc::clone(&release);

    let sleeper = thread::spawn(move || {
        let mut keep = Vec::new();
        let mut handoff = Vec::new();
        for idx in 0..20_000usize {
            // SAFETY: `malloc(1032)` returns 1032 writable bytes when non-null.
            let ptr = unsafe {
                let raw = sigmalloc::malloc(1032);
                assert!(!raw.is_null());
                ptr::write_bytes(raw.cast::<u8>(), 0x7E, 1032);
                raw
            };
            if idx % 40 == 0 {
                keep.push(SendPtr(ptr));
            } else {
                handoff.push(SendPtr(ptr));
            }
        }
        tx.send(handoff).expect("handoff send");
        release_sleeper.wait();
        for item in keep {
            // SAFETY: `item.0` was kept exclusively by `sleeper`.
            unsafe {
                assert_eq!(*item.0.cast::<u8>(), 0x7E);
                sigmalloc::free(item.0);
            }
        }
    });

    let remote_items = rx.recv().expect("handoff recv");
    for item in remote_items {
        // SAFETY: Ownership of `item.0` was transferred via channel.
        unsafe {
            sigmalloc::free(item.0);
        }
    }

    let mut workers = Vec::new();
    for _ in 0..4 {
        workers.push(thread::spawn(|| {
            let mut batch = Vec::with_capacity(12_000);
            for _ in 0..12_000 {
                // SAFETY: `malloc(1032)` returns 1032 writable bytes when non-null.
                unsafe {
                    let ptr = sigmalloc::malloc(1032);
                    assert!(!ptr.is_null());
                    ptr::write_bytes(ptr.cast::<u8>(), 0x33, 1032);
                    batch.push(ptr);
                }
            }
            for ptr in batch {
                // SAFETY: `ptr` is live and owned by this worker.
                unsafe {
                    assert_eq!(*ptr.cast::<u8>(), 0x33);
                    sigmalloc::free(ptr);
                }
            }
        }));
    }
    for worker in workers {
        worker.join().expect("worker join");
    }

    release.wait();
    sleeper.join().expect("sleeper join");
}

#[test]
fn multithreaded_fork_safety_with_post_fork_child_threads() {
    let stop = Arc::new(AtomicBool::new(false));
    let mut churners = Vec::new();
    for _ in 0..4 {
        let stop_flag = Arc::clone(&stop);
        churners.push(thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                // SAFETY: Valid `malloc` / `free` cycle on worker thread.
                unsafe {
                    let p1 = sigmalloc::malloc(128);
                    let p2 = sigmalloc::malloc(96 << 10);
                    let p3 = sigmalloc::malloc(3 << 20);
                    if !p1.is_null() {
                        *p1.cast::<u8>() = 1;
                        sigmalloc::free(p1);
                    }
                    if !p2.is_null() {
                        *p2.cast::<u8>() = 2;
                        sigmalloc::free(p2);
                    }
                    if !p3.is_null() {
                        *p3.cast::<u8>() = 3;
                        sigmalloc::free(p3);
                    }
                }
            }
        }));
    }
    thread::sleep(Duration::from_millis(20));

    for _ in 0..4 {
        // SAFETY: `fork()` while background threads churn heap locks; child spawns a fresh thread
        // (verifying monotonic `owner_id` never collides with vanished parent TCBs) and exits via `_exit`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");
        if pid == 0 {
            extern "C" fn child_worker(_arg: *mut c_void) -> *mut c_void {
                for _ in 0..256 {
                    // SAFETY: Valid allocation and free on post-fork child thread.
                    unsafe {
                        let ptr = sigmalloc::malloc(128);
                        if ptr.is_null() {
                            return ptr::without_provenance_mut(1);
                        }
                        *ptr.cast::<u8>() = 0x77;
                        sigmalloc::free(ptr);
                    }
                }
                ptr::null_mut()
            }

            // SAFETY: Child process after `pthread_atfork` lock release; spawns raw pthread and exits via `_exit`.
            unsafe {
                let child_ptr = sigmalloc::malloc(256);
                let mut ok = !child_ptr.is_null();
                if ok {
                    *child_ptr.cast::<u8>() = 0x99;
                    sigmalloc::free(child_ptr);
                    let mut th: libc::pthread_t = core::mem::zeroed();
                    if libc::pthread_create(&raw mut th, ptr::null(), child_worker, ptr::null_mut())
                        == 0
                    {
                        let mut ret: *mut c_void = ptr::null_mut();
                        libc::pthread_join(th, &raw mut ret);
                        ok = ret.is_null();
                    }
                }
                libc::_exit(i32::from(!ok));
            }
        }
        let mut status: i32 = 0;
        // SAFETY: Waiting for child `pid`.
        let waited = unsafe { libc::waitpid(pid, &raw mut status, 0) };
        assert_eq!(waited, pid);
        assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0);
    }

    stop.store(true, Ordering::Relaxed);
    for th in churners {
        th.join().expect("churner join");
    }
}

#[test]
fn rlimit_as_stepdown_and_foreign_pointer_abort() {
    if let Ok(mode) = std::env::var("SIGMALLOC_SUBPROC_MODE") {
        if mode == "rlimit" {
            let mut vecs = Vec::new();
            for sz in [24usize, 160, 1032, 8208, 65_536, 512 << 10, 2 << 20] {
                let mut buf = vec![0x5Au8; sz];
                buf[0] = 0xA5;
                vecs.push(buf);
            }
            assert_eq!(vecs.len(), 7);
            std::io::stdout()
                .write_all(b"SIGMALLOC_RLIMIT_STEPDOWN_RAN_OK\n")
                .expect("write rlimit subprocess marker");
            return;
        }
        if mode == "foreign_free" {
            let mut stack_var = 42u64;
            // SAFETY: Deliberately passing a foreign stack address in an isolated subprocess
            // to verify `free_large` fails loudly with `SIGABRT`.
            unsafe {
                sigmalloc::free((&raw mut stack_var).cast::<c_void>());
            }
            return;
        }
    }

    let exe = std::env::current_exe().expect("current test binary path");

    let out_rlimit = Command::new("bash")
        .arg("-c")
        .arg("ulimit -v 2097152 && exec \"$1\" --exact rlimit_as_stepdown_and_foreign_pointer_abort --nocapture")
        .arg("--")
        .arg(&exe)
        .env("SIGMALLOC_SUBPROC_MODE", "rlimit")
        .output()
        .expect("spawn rlimit subprocess");
    let stdout_s = String::from_utf8_lossy(&out_rlimit.stdout);
    assert!(
        out_rlimit.status.success() && stdout_s.contains("SIGMALLOC_RLIMIT_STEPDOWN_RAN_OK"),
        "2 GiB RLIMIT_AS step-down subprocess failed: status={} stdout={stdout_s}",
        out_rlimit.status
    );

    let status_foreign = Command::new(&exe)
        .arg("--exact")
        .arg("rlimit_as_stepdown_and_foreign_pointer_abort")
        .env("SIGMALLOC_SUBPROC_MODE", "foreign_free")
        .status()
        .expect("spawn foreign_free subprocess");
    assert_eq!(
        status_foreign.signal(),
        Some(libc::SIGABRT),
        "foreign pointer free must terminate with SIGABRT, got {status_foreign}"
    );
}

#[test]
fn allocator_trait_allocate_grow_zeroed_and_shrink() {
    use std::alloc::Allocator;

    let alloc = sigmalloc::Sigmalloc;

    // Zero-sized allocation and deallocation must succeed without touching the heap.
    let zst_layout = Layout::from_size_align(0, 64).expect("valid zst layout");
    let zst = alloc.allocate(zst_layout).expect("zst allocate");
    assert_eq!(zst.len(), 0);
    assert_eq!(zst.as_ptr().cast::<u8>().addr() % 64, 0);
    // SAFETY: `zst` was returned by `alloc.allocate(zst_layout)`.
    unsafe {
        alloc.deallocate(zst.cast::<u8>(), zst_layout);
    }

    // `allocate_zeroed` -> stamp -> `grow_zeroed` (same align & higher align) -> `shrink` -> `deallocate`.
    let l1 = Layout::from_size_align(48, 16).expect("valid l1");
    let b1 = alloc.allocate_zeroed(l1).expect("allocate_zeroed l1");
    assert_eq!(b1.len(), 48);
    // SAFETY: `b1` holds 48 zero-initialized bytes.
    unsafe {
        assert!(b1.as_ref().iter().all(|&b| b == 0));
        ptr::write_bytes(b1.as_ptr().cast::<u8>(), 0xAB, 48);
    }

    let l2 = Layout::from_size_align(512, 64).expect("valid l2");
    // SAFETY: `b1` is live with `l1` and `l2.size() >= l1.size()`.
    let b2 = unsafe { alloc.grow_zeroed(b1.cast::<u8>(), l1, l2) }.expect("grow_zeroed l2");
    assert_eq!(b2.len(), 512);
    assert_eq!(b2.as_ptr().cast::<u8>().addr() % 64, 0);
    // SAFETY: `b2` holds 48 preserved `0xAB` bytes followed by 464 zero bytes.
    unsafe {
        let slice = b2.as_ref();
        assert!(slice[..48].iter().all(|&b| b == 0xAB));
        assert!(slice[48..].iter().all(|&b| b == 0));
    }

    let l3 = Layout::from_size_align(32, 32).expect("valid l3");
    // SAFETY: `b2` is live with `l2` and `l3.size() <= l2.size()`.
    let b3 = unsafe { alloc.shrink(b2.cast::<u8>(), l2, l3) }.expect("shrink l3");
    assert_eq!(b3.len(), 32);
    assert_eq!(b3.as_ptr().cast::<u8>().addr() % 32, 0);
    // SAFETY: `b3` preserves the first 32 bytes (`0xAB`) and is live with `l3`.
    unsafe {
        assert!(b3.as_ref().iter().all(|&b| b == 0xAB));
        alloc.deallocate(b3.cast::<u8>(), l3);
    }

    // Exercise 64B-aligned `GlobalAlloc` fast paths (`align <= 64 && size > 256`) and slow paths
    // (`<= 256 B`) across the 256 B boundary for `alloc`, `alloc_zeroed`, and `realloc`.
    for &align in &[32usize, 64] {
        for &init_sz in &[64usize, 300] {
            let init = Layout::from_size_align(init_sz, align).expect("valid init layout");
            // SAFETY: `init` has non-zero size.
            let mut p = unsafe { alloc.alloc_zeroed(init) };
            assert!(!p.is_null() && p.addr() % align == 0);
            // SAFETY: `p` holds `init_sz` zeroed bytes.
            unsafe {
                assert!(std::slice::from_raw_parts(p, init_sz).iter().all(|&b| b == 0));
                ptr::write_bytes(p, 0x5A, init_sz);
            }
            let mut cur_sz = init_sz;
            for &next_sz in &[300usize, 1000, 260, 64, 50_000, 300, 32] {
                let cur_layout = Layout::from_size_align(cur_sz, align).expect("valid cur layout");
                // SAFETY: `p` is live with `cur_layout` and `next_sz > 0`.
                p = unsafe { alloc.realloc(p, cur_layout, next_sz) };
                assert!(!p.is_null() && p.addr() % align == 0);
                let check = cur_sz.min(next_sz).min(32);
                // SAFETY: First `check` bytes are preserved `0x5A`.
                unsafe {
                    assert!(std::slice::from_raw_parts(p, check).iter().all(|&b| b == 0x5A));
                }
                cur_sz = next_sz;
            }
            let final_layout = Layout::from_size_align(cur_sz, align).expect("valid final layout");
            // SAFETY: `p` is live with `final_layout`.
            unsafe {
                alloc.dealloc(p, final_layout);
            }
        }
    }
}

#[test]
fn zeroed_med4k_and_large_return_zeroes_across_dirty_and_purged_cycles() {
    // Exercise `calloc`/`alloc_zeroed` across the `> LUT_MAX_SIZE` (`9 KiB..2 MiB`) `Med4K`
    // virgin-preferred path (both warm dirty reuse and post-`MADV_DONTNEED` slice-purge reuse)
    // as well as 4 KiB-backed large zeroed mappings (`> 2 MiB`).
    let sizes = [
        9_216usize,
        16_384,
        24_576,
        49_152,
        65_536,
        128 * 1024,
        512 * 1024,
        1_600 * 1024,
        2 * 1024 * 1024,
        3 * 1024 * 1024,
    ];
    for round in 0..4 {
        let mut ptrs = Vec::with_capacity(sizes.len() * 2);
        for &sz in &sizes {
            for _ in 0..2 {
                // SAFETY: Valid `calloc` request.
                let p = unsafe { sigmalloc::calloc(1, sz) }.cast::<u8>();
                assert!(!p.is_null(), "calloc({sz}) failed on round {round}");
                // SAFETY: `p` has `sz` initialized bytes; check prefix, stride, and tail.
                unsafe {
                    let slice = core::slice::from_raw_parts(p, sz);
                    assert!(
                        slice[..4096.min(sz)].iter().all(|&b| b == 0),
                        "non-zero prefix for size={sz} round={round}"
                    );
                    let mut off = 0usize;
                    while off < sz {
                        assert_eq!(
                            slice[off], 0,
                            "non-zero byte at off={off} size={sz} round={round}"
                        );
                        off += 4096;
                    }
                    assert_eq!(slice[sz - 1], 0, "non-zero tail for size={sz} round={round}");
                    // Dirty every 4 KiB page so subsequent reuse must either `memset` or
                    // have been kernel-zeroed by `MADV_DONTNEED`.
                    ptr::write_bytes(p, 0xCC, sz);
                }
                ptrs.push((p, sz));
            }
        }
        for (p, _sz) in ptrs {
            // SAFETY: `p` was returned by `sigmalloc::calloc`.
            unsafe {
                sigmalloc::free(p.cast::<c_void>());
            }
        }
    }
}

#[test]
fn concurrent_med4k_slice_purge_and_grow_under_contention() {
    let threads = 8usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            let stamp = u8::try_from((tid + 1) * 17).unwrap_or(1);
            let mut live: Vec<(*mut u8, usize)> = Vec::new();
            for step in 0..80usize {
                let sz = match (step + tid) % 5 {
                    0 => 12 * 1024,
                    1 => 48 * 1024,
                    2 => 160 * 1024,
                    3 => 640 * 1024,
                    _ => 1_600 * 1024,
                };
                // SAFETY: Valid `calloc` / `realloc` / `free` calls.
                unsafe {
                    let p = sigmalloc::calloc(1, sz).cast::<u8>();
                    assert!(!p.is_null());
                    assert_eq!(*p, 0);
                    assert_eq!(*p.add(sz - 1), 0);
                    *p = stamp;
                    *p.add(sz - 1) = stamp;

                    if (step + tid) % 3 == 0 && sz <= 640 * 1024 {
                        let grown_sz = sz + 128 * 1024;
                        let gp = sigmalloc::realloc(p.cast::<c_void>(), grown_sz).cast::<u8>();
                        assert!(!gp.is_null());
                        assert_eq!(*gp, stamp);
                        assert_eq!(*gp.add(sz - 1), stamp);
                        *gp.add(grown_sz - 1) = stamp;
                        live.push((gp, grown_sz));
                    } else {
                        live.push((p, sz));
                    }

                    if live.len() > 6 {
                        let (old_p, old_sz) = live.swap_remove(step % live.len());
                        assert_eq!(*old_p, stamp);
                        assert_eq!(*old_p.add(old_sz - 1), stamp);
                        sigmalloc::free(old_p.cast::<c_void>());
                    }
                }
            }
            for (p, sz) in live {
                // SAFETY: `p` is live with `sz` bytes stamped at both ends.
                unsafe {
                    assert_eq!(*p, stamp);
                    assert_eq!(*p.add(sz - 1), stamp);
                    sigmalloc::free(p.cast::<c_void>());
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("med4k stress worker panicked");
    }
}

#[test]
fn realloc_shrink_policy_across_tbin_large_slab_and_medium() {
    // `< 128 B`: stays in place on shrink.
    // SAFETY: Valid `malloc` / `realloc` / `free` calls.
    unsafe {
        let small = sigmalloc::malloc(96);
        assert!(!small.is_null());
        ptr::write_bytes(small.cast::<u8>(), 0x3A, 96);
        let retained = sigmalloc::realloc(small, 24);
        assert_eq!(retained, small);
        assert_eq!(*retained.cast::<u8>(), 0x3A);
        sigmalloc::free(retained);
    }

    // `>= 128 B` `tbin` class (`640 B`): `> 50%` stays in place, `<= 50%` shrinks to smaller class.
    // SAFETY: Valid `malloc` / `realloc` / `malloc_usable_size` / `free` calls.
    unsafe {
        let orig = sigmalloc::malloc(640);
        assert!(!orig.is_null());
        for i in 0..640usize {
            *orig.cast::<u8>().add(i) = (i & 0xFF) as u8;
        }
        let kept = sigmalloc::realloc(orig, 384);
        assert_eq!(kept, orig);
        let shrunk = sigmalloc::realloc(kept, 144);
        assert!(!shrunk.is_null());
        assert_ne!(shrunk, orig);
        assert!(sigmalloc::malloc_usable_size(shrunk) < 640);
        for i in 0..144usize {
            assert_eq!(*shrunk.cast::<u8>().add(i), (i & 0xFF) as u8);
        }
        sigmalloc::free(shrunk);
    }

    // Large slab class (`ci=44..52`, e.g. `32 KiB`): `<= 50%` shrinks, `> 50%` stays in place.
    // SAFETY: Valid `malloc` / `realloc` / `malloc_usable_size` / `free` calls.
    unsafe {
        let orig = sigmalloc::malloc(32_768);
        assert!(!orig.is_null());
        ptr::write_bytes(orig.cast::<u8>(), 0x5C, 32_768);
        let kept = sigmalloc::realloc(orig, 20_000);
        assert_eq!(kept, orig);
        let shrunk = sigmalloc::realloc(kept, 1024);
        assert!(!shrunk.is_null());
        assert_ne!(shrunk, orig);
        assert!(sigmalloc::malloc_usable_size(shrunk) < 32_768);
        assert!(core::slice::from_raw_parts(shrunk.cast::<u8>(), 1024).iter().all(|&b| b == 0x5C));
        sigmalloc::free(shrunk);
    }

    // Medium span (`256 KiB`): `<= 50%` shrinks (`size > cap >> 1` strict).
    // SAFETY: Valid `malloc` / `realloc` / `malloc_usable_size` / `free` calls.
    unsafe {
        let orig = sigmalloc::malloc(256 * 1024);
        assert!(!orig.is_null());
        ptr::write_bytes(orig.cast::<u8>(), 0x7D, 256 * 1024);
        let kept = sigmalloc::realloc(orig, 192 * 1024);
        assert_eq!(kept, orig);
        let shrunk = sigmalloc::realloc(kept, 128 * 1024);
        assert!(!shrunk.is_null());
        assert_ne!(shrunk, orig);
        assert!(sigmalloc::malloc_usable_size(shrunk) < 256 * 1024);
        assert_eq!(*shrunk.cast::<u8>(), 0x7D);
        assert_eq!(*shrunk.cast::<u8>().add(128 * 1024 - 1), 0x7D);
        sigmalloc::free(shrunk);
    }
}

#[test]
fn deferred_4k_drain_on_large_thp_and_large_slab_contention() {
    // Exercise deferred `dirty_empty_4k` segments drained when a large THP mapping extends peak,
    // and concurrent `ci=44..52` large-slab reuse.
    let mut med4k = Vec::new();
    for _ in 0..8 {
        // SAFETY: Valid `calloc` request routed to `Med4K`.
        let p = unsafe { sigmalloc::calloc(1, 512 * 1024) };
        assert!(!p.is_null());
        // SAFETY: `p` has 512 KiB writable bytes.
        unsafe {
            ptr::write_bytes(p.cast::<u8>(), 0xAA, 512 * 1024);
        }
        med4k.push(p);
    }
    for p in med4k {
        // SAFETY: `p` is a live allocation.
        unsafe {
            sigmalloc::free(p);
        }
    }
    // SAFETY: Peak-extending `4 MiB` large THP allocation drains deferred empty 4K segments.
    unsafe {
        let large = sigmalloc::malloc(4 << 20);
        assert!(!large.is_null());
        *large.cast::<u8>() = 0x11;
        *large.cast::<u8>().add((4 << 20) - 1) = 0x22;
        sigmalloc::free(large);
    }

    // Reallocate `calloc(512 KiB)` to confirm any lazily purged `dirty_empty_4k` segment is zeroed.
    // Exact `malloc_trim(0)` return-value assertions live in `tests/verify_trim.rs` (isolated process).
    for _ in 0..8 {
        // SAFETY: Valid `calloc` request.
        unsafe {
            let p = sigmalloc::calloc(1, 512 * 1024);
            assert!(!p.is_null());
            let slice = core::slice::from_raw_parts(p.cast::<u8>(), 512 * 1024);
            assert!(slice.iter().all(|&b| b == 0));
            ptr::write_bytes(p.cast::<u8>(), 0xBB, 512 * 1024);
            sigmalloc::free(p);
        }
    }

    // Concurrent `ci=44..52` (`16 KiB` / `48 KiB`) per-thread large-slab allocation and reuse.
    let barrier = Arc::new(Barrier::new(6));
    let mut workers = Vec::with_capacity(6);
    for tid in 0..6usize {
        let bar = Arc::clone(&barrier);
        workers.push(thread::spawn(move || {
            bar.wait();
            let stamp = u8::try_from(0x40 + tid).unwrap_or(0x40);
            let mut local = Vec::new();
            for step in 0..64usize {
                let sz = if (step + tid) % 2 == 0 { 16_384 } else { 49_152 };
                // SAFETY: Valid `malloc` / `free` of large-slab classes `ci=44..52`.
                unsafe {
                    let p = sigmalloc::malloc(sz).cast::<u8>();
                    assert!(!p.is_null());
                    *p = stamp;
                    *p.add(sz - 1) = stamp;
                    local.push((p, sz));
                    if local.len() > 8 {
                        let (op, osz) = local.swap_remove(step % local.len());
                        assert_eq!(*op, stamp);
                        assert_eq!(*op.add(osz - 1), stamp);
                        sigmalloc::free(op.cast::<c_void>());
                    }
                }
            }
            for (p, sz) in local {
                // SAFETY: `p` is live with `sz` bytes.
                unsafe {
                    assert_eq!(*p, stamp);
                    assert_eq!(*p.add(sz - 1), stamp);
                    sigmalloc::free(p.cast::<c_void>());
                }
            }
        }));
    }
    for w in workers {
        w.join().expect("large-slab contention worker panicked");
    }
}

#[test]
fn dense_tier_zeroed_promotion_and_64k_medium_reuse_stay_zeroed() {
    // Trigger `ZEROED_TIER_SEEN` promotion for `128 KiB` by requesting `256 KiB` >= 6 times,
    // then verify dirty -> free -> `calloc(128 KiB)` and `calloc(64 KiB)` return all zeroes.
    let mut primes = Vec::with_capacity(8);
    for _ in 0..8 {
        // SAFETY: Valid `calloc` request.
        let p = unsafe { sigmalloc::calloc(1, 256 * 1024) };
        assert!(!p.is_null());
        primes.push(p);
    }
    for p in primes {
        // SAFETY: `p` is a live `256 KiB` allocation.
        unsafe {
            sigmalloc::free(p);
        }
    }

    for sz in [64 * 1024usize, 128 * 1024usize] {
        for round in 0..4 {
            let mut batch = Vec::with_capacity(16);
            for _ in 0..16 {
                // SAFETY: Valid `calloc` request.
                let p = unsafe { sigmalloc::calloc(1, sz) }.cast::<u8>();
                assert!(!p.is_null());
                // SAFETY: `p` holds `sz` zero-initialized bytes.
                unsafe {
                    let slice = core::slice::from_raw_parts(p, sz);
                    assert!(
                        slice.iter().all(|&b| b == 0),
                        "non-zero byte in calloc({sz}) round {round}"
                    );
                    ptr::write_bytes(p, 0xEE, sz);
                }
                batch.push(p);
            }
            for p in batch {
                // SAFETY: `p` is a live allocation.
                unsafe {
                    sigmalloc::free(p.cast::<c_void>());
                }
            }
        }
    }
}

#[test]
fn global_alloc_realloc_respects_layout_size_and_shrink() {
    // Exercises Rust `GlobalAlloc::realloc` across sub-class sizes (20 B -> 40 B -> 300 B -> 20 B -> 40 KiB -> 3 MiB -> 64 B)
    // to ensure copies are bounded by `layout.size().min(new_size)` rather than rounded class capacity.
    let mut layout = Layout::from_size_align(20, 1).expect("valid layout");
    // SAFETY: `layout` has non-zero size.
    let mut ptr = unsafe { ALLOC.alloc(layout) };
    assert!(!ptr.is_null());
    // SAFETY: `ptr` holds 20 writable bytes.
    unsafe {
        for i in 0..20usize {
            *ptr.add(i) = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
    }

    for next_size in [40usize, 300, 100, 20, 40 * 1024, 3 << 20, 64] {
        let keep = layout.size().min(next_size);
        // SAFETY: `ptr` is live with `layout` and `next_size > 0`.
        let next = unsafe { ALLOC.realloc(ptr, layout, next_size) };
        assert!(!next.is_null());
        // SAFETY: First `keep` bytes match previous prefix; write fresh bytes across `next_size`.
        unsafe {
            for i in 0..keep.min(20) {
                assert_eq!(*next.add(i), (i as u8).wrapping_mul(7).wrapping_add(3));
            }
            if next_size > keep {
                ptr::write_bytes(next.add(keep), 0xCC, next_size - keep);
            }
        }
        ptr = next;
        layout = Layout::from_size_align(next_size, 1).expect("valid layout");
    }

    // SAFETY: `ptr` is live with `layout`.
    unsafe {
        ALLOC.dealloc(ptr, layout);
    }
}

#[test]
fn failed_huge_malloc_leaves_allocator_healthy() {
    // A speculative huge allocation that fails `mmap` must return null without poisoning `peak_rss_units`
    // or breaking subsequent allocations. `black_box` prevents LLVM from eliding the unused `malloc`.
    // SAFETY: Valid C `malloc` call with an unsatisfiable size.
    let huge =
        std::hint::black_box(unsafe { sigmalloc::malloc(std::hint::black_box(1usize << 60)) });
    assert!(huge.is_null());

    // SAFETY: Valid C `malloc` and `free` after failed huge probe.
    unsafe {
        let p = sigmalloc::malloc(4 << 20);
        assert!(!p.is_null());
        *p.cast::<u8>() = 0x55;
        sigmalloc::free(p);
    }
}

#[test]
fn in_place_global_alloc_realloc_reborrow_tail_is_writable() {
    // Exact-length `&mut [u8]` reborrow followed by in-place `GlobalAlloc::realloc` growth across
    // slab, medium (retained + slice-grown), and large (page-rounded slack) must widen provenance.
    for (old_sz, new_sz, align, must_stay_in_place) in [
        (20usize, 28usize, 1usize, true),
        (50_000, 60_000, 64, true),
        (50_000, 96_000, 64, false),
        ((3 << 20) + 100, (3 << 20) + 2000, 64, true),
    ] {
        let old_layout = Layout::from_size_align(old_sz, align).expect("valid old layout");
        let new_layout = Layout::from_size_align(new_sz, align).expect("valid new layout");
        // SAFETY: `old_layout` has non-zero size.
        let ptr = unsafe { ALLOC.alloc_zeroed(old_layout) };
        assert!(!ptr.is_null());
        // Narrow provenance through an exact-length mutable slice before passing to `realloc`.
        // SAFETY: `ptr` owns `old_sz` zeroed bytes.
        let narrowed = unsafe {
            let slice = core::slice::from_raw_parts_mut(ptr, old_sz);
            slice[0] = 0xA5;
            slice[old_sz - 1] = 0x5A;
            slice.as_mut_ptr()
        };
        // SAFETY: `narrowed` is live with `old_layout` and `new_sz >= old_sz`.
        let grown = unsafe { ALLOC.realloc(narrowed, old_layout, new_sz) };
        assert!(!grown.is_null());
        if must_stay_in_place {
            assert_eq!(grown.addr(), narrowed.addr());
        }
        // SAFETY: Initialize the uninitialized grown tail through raw pointers before forming
        // `&mut [u8]` over the full `new_sz` allocation.
        unsafe {
            ptr::write_bytes(grown.add(old_sz), 0, new_sz - old_sz);
            let out = core::slice::from_raw_parts_mut(grown, new_sz);
            assert_eq!(out[0], 0xA5);
            assert_eq!(out[old_sz - 1], 0x5A);
            out[old_sz] = 0xCC;
            out[new_sz - 1] = 0xDD;
            ALLOC.dealloc(grown, new_layout);
        }
    }
}

#[test]
fn narrowed_dealloc_reuse_preserves_full_class_provenance() {
    // Releasing a pointer narrowed to 20 B through `&mut [u8]` into `tbin` and immediately
    // reallocating 32 B in the same class must return a pointer with full 32 B provenance.
    let small = Layout::from_size_align(20, 1).expect("valid 20 B layout");
    let full = Layout::from_size_align(32, 1).expect("valid 32 B layout");
    // SAFETY: Non-zero layouts, exclusive ownership of each allocation.
    unsafe {
        let p = ALLOC.alloc(small);
        assert!(!p.is_null());
        let orig_addr = p.addr();
        ptr::write_bytes(p, 0x11, 20);
        let narrowed = core::slice::from_raw_parts_mut(p, 20).as_mut_ptr();
        ALLOC.dealloc(narrowed, small);

        let reused = ALLOC.alloc(full);
        assert!(!reused.is_null());
        assert_eq!(reused.addr(), orig_addr);
        ptr::write_bytes(reused, 0x22, 32);
        assert_eq!(*reused.add(31), 0x22);
        ALLOC.dealloc(reused, full);
    }
}
