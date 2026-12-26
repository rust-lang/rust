//! OS memory mapping, dynamic page size, incremental `PROT_NONE` arena commit,
//! `errno` RAII preservation, and `pthread_atfork` lock hierarchy.

use core::cell::{Cell, SyncUnsafeCell};
use core::ffi::{c_int, c_void};
use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use core::{hint, ptr};

use crate::classes::{
    BITMAP_WORDS_PER_SLICE, CANDIDATE_ARENA_SEGS, MAX_ALLOC_SIZE, META_THP_MIN_SEGS, NUM_CLASSES,
    SEG_MASK, SEG_SHIFT, SEG_SIZE, SHARDS, SLICES_PER_SEG,
};
use crate::large::LARGE_LOCK;
use crate::segment::{PURGE_LOCK, SEG_LOCK, Segment};
use crate::slab::{SHARD_POOLS, Slab};
use crate::tbin::{TBIN_POOL_LOCK, thread_exit};

// Linux `MADV_COLLAPSE` (since 6.1); not always exposed in older `libc` targets.
pub(crate) const MADV_COLLAPSE: c_int = 25;

// Monotonic never-reused thread owner token (immune to post-`fork()` TCB address reuse).
pub(crate) static NEXT_OWNER_ID: AtomicUsize = AtomicUsize::new(1);

// === Global arena bounds & immutable write-once maps ===

#[repr(C, align(128))]
pub(crate) struct ArenaBounds {
    // `base` preserves full `mmap` pointer provenance over `[combined_raw .. combined_raw + combined_cap)`.
    // Before first commit, `committed_slices == 0`, so `gslice < committed_slices` is false for all pointers.
    pub base: AtomicPtr<u8>,
    pub committed_slices: AtomicUsize,
    pub total_segs: AtomicU32,
    pub arena_ok: AtomicBool,
}

pub(crate) static ARENA_BOUNDS: ArenaBounds = ArenaBounds {
    base: AtomicPtr::new(ptr::null_mut()),
    committed_slices: AtomicUsize::new(0),
    total_segs: AtomicU32::new(0),
    arena_ok: AtomicBool::new(false),
};

/// Immutable table pointers and capacities written once inside `arena_init_once` before `arena_ok` publication.
#[repr(C, align(64))]
pub(crate) struct ArenaMaps {
    pub slice_off: *mut u8,
    pub all_slabs: *mut Slab,
    pub all_bitmaps: *mut AtomicU64,
    pub all_segs: *mut Segment,
    pub combined_raw: *mut u8,
    pub slice_off_cap: usize,
    pub slabs_cap: usize,
    pub bitmaps_cap: usize,
    pub segs_cap: usize,
}

// SAFETY: Written once inside `pthread_once` before `arena_ok.store(true, Release)` and read-only thereafter.
unsafe impl Sync for ArenaMaps {}

static ARENA_MAPS: SyncUnsafeCell<ArenaMaps> = SyncUnsafeCell::new(ArenaMaps {
    slice_off: ptr::null_mut(),
    all_slabs: ptr::null_mut(),
    all_bitmaps: ptr::null_mut(),
    all_segs: ptr::null_mut(),
    combined_raw: ptr::null_mut(),
    slice_off_cap: 0,
    slabs_cap: 0,
    bitmaps_cap: 0,
    segs_cap: 0,
});

#[inline]
pub(crate) unsafe fn arena_maps() -> &'static ArenaMaps {
    // SAFETY: Caller synchronized-with `arena_init_once` either via `arena_ok.load(Acquire)` or
    // via receiving a live arena pointer whose allocation happened-after `arena_init_once`.
    unsafe { &*ARENA_MAPS.get() }
}

/// Mutable commit watermarks owned exclusively by `SegState` under `SEG_LOCK`.
pub(crate) struct CommitWatermarks {
    pub committed_segs: u32,
    pub sc_committed: usize,
    pub so_committed: usize,
    pub slabs_committed: usize,
    pub bitmaps_committed: usize,
    pub segs_committed: usize,
    pub meta_thp_upgraded: bool,
}

impl CommitWatermarks {
    pub(crate) const ZERO: Self = Self {
        committed_segs: 0,
        sc_committed: 0,
        so_committed: 0,
        slabs_committed: 0,
        bitmaps_committed: 0,
        segs_committed: 0,
        meta_thp_upgraded: false,
    };
}

static ARENA_ONCE: SyncUnsafeCell<libc::pthread_once_t> =
    SyncUnsafeCell::new(libc::PTHREAD_ONCE_INIT);
#[thread_local]
static IN_ARENA_INIT: Cell<bool> = Cell::new(false);
pub(crate) static EXIT_KEY: SyncUnsafeCell<libc::pthread_key_t> = SyncUnsafeCell::new(0);
pub(crate) static EXIT_KEY_OK: AtomicBool = AtomicBool::new(false);

#[inline]
pub(crate) fn slice_class_ptr(base_ptr: *mut u8) -> *mut AtomicU8 {
    // `slice_class` (1 byte per 32 KiB slice = 2 MiB max) sits immediately below `base_ptr` inside
    // the same `combined` `mmap` reservation, avoiding 2 MiB-aligned in-band header L3 set aliasing
    // while preserving valid provenance from `base_ptr`.
    base_ptr.wrapping_sub(SEG_SIZE).cast::<AtomicU8>()
}

#[inline]
pub(crate) fn ensure_arena_init() -> bool {
    if ARENA_BOUNDS.arena_ok.load(Ordering::Acquire) {
        return true;
    }
    ensure_arena_init_slow()
}

/// Commits arena segments and backing metadata up through `min_segs` under `SEG_LOCK`,
/// backing off from chunked growth to exact `min_segs` under strict overcommit / `RLIMIT_DATA`.
pub(crate) fn commit_segments_locked(wm: &mut CommitWatermarks, min_segs: u32) -> bool {
    let _guard = ErrnoGuard::new();
    let total = ARENA_BOUNDS.total_segs.load(Ordering::Relaxed);
    if min_segs > total {
        return false;
    }
    if min_segs <= wm.committed_segs {
        return true;
    }
    let ps = page_size();
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    // SAFETY: `ensure_arena_init` completed before any caller acquired `SEG_LOCK` to commit segments.
    let maps = unsafe { arena_maps() };

    let step = if wm.committed_segs < 16u32 { 8u32 } else { 32u32 };
    let target_segs = wm.committed_segs.saturating_add(step).max(min_segs).min(total);
    if try_commit_to(wm, maps, base_ptr, target_segs, ps) {
        return true;
    }
    target_segs > min_segs && try_commit_to(wm, maps, base_ptr, min_segs, ps)
}

// === Thread-local `errno` preservation ===

#[inline]
pub(crate) fn set_errno(err: c_int) {
    // SAFETY: `__errno_location` returns the calling thread's TLS `errno` address on glibc/Linux.
    unsafe {
        *libc::__errno_location() = err;
    }
}

pub(crate) struct ErrnoGuard {
    saved: c_int,
}

impl ErrnoGuard {
    #[inline]
    pub(crate) fn new() -> Self {
        // SAFETY: `__errno_location` returns valid thread-local storage.
        let saved = unsafe { *libc::__errno_location() };
        Self { saved }
    }
}

impl Drop for ErrnoGuard {
    #[inline]
    fn drop(&mut self) {
        set_errno(self.saved);
    }
}

// === 4-byte Linux futex mutex (`std::sys::sync::mutex::futex` 3-state algorithm) ===

const MUTEX_UNLOCKED: u32 = 0;
const MUTEX_LOCKED: u32 = 1;
const MUTEX_CONTENDED: u32 = 2;

pub(crate) struct FutexMutex {
    state: AtomicU32,
}

impl FutexMutex {
    pub(crate) const fn new() -> Self {
        Self { state: AtomicU32::new(MUTEX_UNLOCKED) }
    }

    #[inline]
    pub(crate) fn lock(&self) {
        if self
            .state
            .compare_exchange(MUTEX_UNLOCKED, MUTEX_LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.lock_contended();
        }
    }

    #[inline]
    pub(crate) unsafe fn unlock(&self) {
        if self.state.swap(MUTEX_UNLOCKED, Ordering::Release) == MUTEX_CONTENDED {
            self.wake_one();
        }
    }

    fn spin(&self) -> u32 {
        let mut spins = 100u32;
        loop {
            // Read-only `Relaxed` load avoids MESI write-invalidation traffic while spinning.
            let state = self.state.load(Ordering::Relaxed);
            if state != MUTEX_LOCKED || spins == 0 {
                return state;
            }
            hint::spin_loop();
            spins -= 1;
        }
    }

    #[cold]
    #[inline(never)]
    extern "rust-cold" fn lock_contended(&self) {
        let mut state = self.spin();
        if state == MUTEX_UNLOCKED {
            match self.state.compare_exchange(
                MUTEX_UNLOCKED,
                MUTEX_LOCKED,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(cur) => state = cur,
            }
        }

        loop {
            if state != MUTEX_CONTENDED
                && self.state.swap(MUTEX_CONTENDED, Ordering::Acquire) == MUTEX_UNLOCKED
            {
                return;
            }
            let _guard = ErrnoGuard::new();
            // SAFETY: `self.state` is a valid aligned `AtomicU32` address for `FUTEX_WAIT_PRIVATE`.
            unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    self.state.as_ptr(),
                    libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                    MUTEX_CONTENDED,
                    ptr::null::<libc::timespec>(),
                );
            }
            state = self.spin();
        }
    }

    #[cold]
    #[inline(never)]
    extern "rust-cold" fn wake_one(&self) {
        let _guard = ErrnoGuard::new();
        // SAFETY: `self.state` is a valid aligned `AtomicU32` address for `FUTEX_WAKE_PRIVATE`;
        // `FUTEX_WAKE` takes a 32-bit `val` (`u32`) wake count.
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                self.state.as_ptr(),
                libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
                1u32,
            );
        }
    }
}

/// A 128-byte-aligned mutex isolating standalone global locks across adjacent cache-line pairs.
#[repr(C, align(128))]
pub(crate) struct AlignedMutex(FutexMutex);

impl AlignedMutex {
    pub(crate) const fn new() -> Self {
        Self(FutexMutex::new())
    }

    #[inline]
    pub(crate) fn lock(&self) {
        self.0.lock();
    }

    #[inline]
    pub(crate) unsafe fn unlock(&self) {
        // SAFETY: Caller holds this mutex.
        unsafe {
            self.0.unlock();
        }
    }
}

// === Mapping policies & dynamic page size ===

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MmapReserve {
    NoReserve,
    Commit,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThpPolicy {
    Hugepage,
    Normal,
}

static OS_PAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
// Set once in `arena_init_once` if system THP or mTHP is configured as `[always]`; avoids issuing
// `MADV_NOHUGEPAGE` syscalls on standard `madvise` / `never` hosts.
static NEED_NOHUGEPAGE: AtomicBool = AtomicBool::new(false);

#[inline]
pub(crate) fn thp_2m_supported() -> bool {
    // 2 MiB PMD THP applies only to 4 KiB base-page kernels (64 KiB aarch64 kernels use 512 MiB PMDs).
    page_size() == 4096
}

#[inline]
pub(crate) fn need_nohugepage() -> bool {
    NEED_NOHUGEPAGE.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn page_size() -> usize {
    let cached = OS_PAGE_SIZE.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    init_page_size_slow()
}

// Use power-of-two bitmasks instead of `usize::next_multiple_of` / `is_multiple_of` for runtime
// alignments (`page_size()`, `align`): `core` implements those via `%`, emitting `divq` + a
// divide-by-zero panic check.
#[inline]
pub(crate) const fn round_up_pow2(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

#[inline]
pub(crate) const fn checked_round_up_pow2(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    match val.checked_add(align - 1) {
        Some(rounded) => Some(rounded & !(align - 1)),
        None => None,
    }
}

pub(crate) fn os_mmap_aligned(
    size: usize,
    align: usize,
    prot: c_int,
    reserve: MmapReserve,
    thp: ThpPolicy,
) -> *mut u8 {
    let ps = page_size();
    let eff_align = align.max(ps);
    let Some(aligned_size) = checked_round_up_pow2(size, ps) else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };
    if aligned_size == 0 || aligned_size > MAX_ALLOC_SIZE {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    let extra = eff_align - ps;
    let Some(total_map) = aligned_size.checked_add(extra) else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };

    let mut flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
    if reserve == MmapReserve::NoReserve {
        flags |= libc::MAP_NORESERVE;
    }

    // SAFETY: Anonymous private mapping with validated length.
    let raw = unsafe { libc::mmap(ptr::null_mut(), total_map, prot, flags, -1, 0) };
    if raw == libc::MAP_FAILED {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    crate::stats::stat!(on_mmap, total_map);

    let raw_addr = raw.addr();
    let aligned_addr = round_up_pow2(raw_addr, eff_align);
    let prefix = aligned_addr - raw_addr;
    let suffix = extra - prefix;

    // Standard over-map-and-trim alignment idiom: partial `munmap` trims unused prefix/suffix pages
    // while `out` retains provenance from `raw` and accesses only `[aligned_addr .. +aligned_size)`.
    if prefix > 0 {
        // SAFETY: `raw_addr` and `prefix` are exact multiples of `ps`.
        unsafe {
            libc::munmap(raw, prefix);
        }
        crate::stats::stat!(on_munmap, prefix);
    }
    if suffix > 0 {
        // SAFETY: `aligned_addr + aligned_size` and `suffix` are exact multiples of `ps`.
        unsafe {
            libc::munmap(raw.with_addr(aligned_addr + aligned_size), suffix);
        }
        crate::stats::stat!(on_munmap, suffix);
    }

    let out = raw.with_addr(aligned_addr).cast::<u8>();
    if prot != libc::PROT_NONE {
        if thp == ThpPolicy::Hugepage && aligned_size >= SEG_SIZE && ps == 4096 {
            let thp_len = aligned_size & !SEG_MASK;
            if thp_len > 0 {
                let _guard = ErrnoGuard::new();
                // SAFETY: Advisory `MADV_HUGEPAGE` on our newly mapped range; `ErrnoGuard` preserves `errno`.
                unsafe {
                    libc::madvise(out.cast::<c_void>(), thp_len, libc::MADV_HUGEPAGE);
                }
                crate::stats::stat!(on_madv_hugepage, thp_len);
            }
        } else if thp == ThpPolicy::Normal && need_nohugepage() {
            let _guard = ErrnoGuard::new();
            // SAFETY: Advisory `MADV_NOHUGEPAGE` on our newly mapped 4K-policy range.
            unsafe {
                libc::madvise(out.cast::<c_void>(), aligned_size, libc::MADV_NOHUGEPAGE);
            }
        }
    }
    out
}

// === Cold bootstrap, `pthread_atfork`, and incremental `mprotect` helpers ===

#[cold]
#[inline(never)]
extern "rust-cold" fn init_page_size_slow() -> usize {
    let _guard = ErrnoGuard::new();
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and allocation-free.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let ps = usize::try_from(raw).ok().filter(|val| val.is_power_of_two()).unwrap_or(4096);
    OS_PAGE_SIZE.store(ps, Ordering::Relaxed);
    ps
}

#[cold]
#[inline(never)]
extern "rust-cold" fn ensure_arena_init_slow() -> bool {
    if IN_ARENA_INIT.get() {
        return false;
    }
    // SAFETY: `ARENA_ONCE` is a valid static `pthread_once_t`; `IN_ARENA_INIT` prevents self-deadlock
    // if a libc hook inside `arena_init_once` allocates (reentrant callers route to `alloc_large`).
    unsafe {
        libc::pthread_once(ARENA_ONCE.get(), arena_init_once);
    }
    ARENA_BOUNDS.arena_ok.load(Ordering::Acquire)
}

// Global lock hierarchy across all runtime paths and `pthread_atfork`:
//   `TBIN_POOL_LOCK` -> `PURGE_LOCK` -> `SEG_LOCK` -> `LARGE_LOCK` -> `SHARD_POOLS[0..SHARDS][0..NUM_CLASSES]`.
// No code path acquires a lock to the left while holding one to the right (`pool.lock` callers
// always unlock `pool.lock` before calling `seg_free_slices`, which acquires `SEG_LOCK`, and
// `PURGE_LOCK` wraps every outside-`SEG_LOCK` purge batch so `fork()` never orphans segments).
#[cold]
extern "C" fn fork_prepare() {
    TBIN_POOL_LOCK.lock();
    PURGE_LOCK.lock();
    SEG_LOCK.lock();
    LARGE_LOCK.lock();
    // Explicit indexed `while` loops match `fork_release_all` and prevent LLVM from unrolling
    // 52 lock attempts (~2.7 KiB of cold code bloat).
    let mut sh = 0;
    while sh < SHARDS {
        let mut ci = 0;
        while ci < NUM_CLASSES {
            SHARD_POOLS[sh][ci].lock.lock();
            ci += 1;
        }
        sh += 1;
    }
}

#[cold]
extern "C" fn fork_release_all() {
    // SAFETY: `fork_prepare` acquired every lock in exact forward hierarchy order.
    unsafe {
        let mut sh = SHARDS;
        while sh > 0 {
            sh -= 1;
            let mut ci = NUM_CLASSES;
            while ci > 0 {
                ci -= 1;
                SHARD_POOLS[sh][ci].lock.unlock();
            }
        }
        LARGE_LOCK.unlock();
        SEG_LOCK.unlock();
        PURGE_LOCK.unlock();
        TBIN_POOL_LOCK.unlock();
    }
}

#[cold]
#[inline(never)]
fn sysfs_contains_always(path: &core::ffi::CStr) -> bool {
    // SAFETY: Read-only open/read/close of a static null-terminated sysfs path on stack storage.
    unsafe {
        let fd = libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
        if fd < 0 {
            return false;
        }
        let mut buf = [0u8; 64];
        let n = libc::read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len());
        libc::close(fd);
        if n <= 0 {
            return false;
        }
        let bytes = &buf[..n.cast_unsigned()];
        bytes.windows(8).any(|w| w == b"[always]")
    }
}

#[cold]
fn detect_thp_always() -> bool {
    const PATHS: [&core::ffi::CStr; 10] = [
        c"/sys/kernel/mm/transparent_hugepage/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-8kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-16kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-32kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-128kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-256kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-512kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-1024kB/enabled",
        c"/sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled",
    ];
    PATHS.iter().any(|&p| sysfs_contains_always(p))
}

#[cold]
extern "C" fn arena_init_once() {
    let _guard = ErrnoGuard::new();
    IN_ARENA_INIT.set(true);
    let ps = page_size();
    NEED_NOHUGEPAGE.store(detect_thp_always(), Ordering::Relaxed);

    // SAFETY: Registers TLS destructor key once inside `pthread_once`.
    if unsafe { libc::pthread_key_create(EXIT_KEY.get(), Some(thread_exit)) } == 0 {
        EXIT_KEY_OK.store(true, Ordering::Relaxed);
    }

    // SAFETY: Fork handlers enforce strict lock hierarchy across multithreaded `fork()`.
    unsafe {
        let _ = libc::pthread_atfork(
            Some(fork_prepare),
            Some(fork_release_all),
            Some(fork_release_all),
        );
    }

    reserve_arena_tables(ps);
    IN_ARENA_INIT.set(false);
}

#[cold]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "os_mmap_aligned returns SEG_SIZE- or page-aligned mappings (>= 4096 bytes)"
)]
fn reserve_arena_tables(ps: usize) {
    for nsegs in CANDIDATE_ARENA_SEGS {
        let seg_count = nsegs as usize;
        let nslices = seg_count * SLICES_PER_SEG;
        let arena_bytes = seg_count << SEG_SHIFT;
        let combined_cap = SEG_SIZE + arena_bytes;
        let slabs_cap = round_up_pow2(nslices * size_of::<Slab>(), SEG_SIZE);
        let bitmaps_cap =
            round_up_pow2(nslices * BITMAP_WORDS_PER_SLICE * size_of::<u64>(), SEG_SIZE);
        let slice_off_cap = round_up_pow2(nslices, SEG_SIZE);
        let segs_cap = round_up_pow2(seg_count * size_of::<Segment>(), ps);

        let combined = os_mmap_aligned(
            combined_cap,
            SEG_SIZE,
            libc::PROT_NONE,
            MmapReserve::NoReserve,
            ThpPolicy::Normal,
        );
        let slabs_mem = os_mmap_aligned(
            slabs_cap,
            SEG_SIZE,
            libc::PROT_NONE,
            MmapReserve::NoReserve,
            ThpPolicy::Normal,
        );
        let bitmaps_mem = os_mmap_aligned(
            bitmaps_cap,
            SEG_SIZE,
            libc::PROT_NONE,
            MmapReserve::NoReserve,
            ThpPolicy::Normal,
        );
        let off_mem = os_mmap_aligned(
            slice_off_cap,
            SEG_SIZE,
            libc::PROT_NONE,
            MmapReserve::NoReserve,
            ThpPolicy::Normal,
        );
        let segs_mem = os_mmap_aligned(
            segs_cap,
            ps,
            libc::PROT_NONE,
            MmapReserve::NoReserve,
            ThpPolicy::Normal,
        );

        if !combined.is_null()
            && !slabs_mem.is_null()
            && !bitmaps_mem.is_null()
            && !off_mem.is_null()
            && !segs_mem.is_null()
        {
            // SAFETY: Single-threaded inside `pthread_once` before `arena_ok` publication;
            // `combined.add(SEG_SIZE)` preserves full `mmap` provenance over the entire arena.
            unsafe {
                let base_ptr = combined.add(SEG_SIZE);
                let maps = &mut *ARENA_MAPS.get();
                maps.combined_raw = combined;
                maps.slice_off = off_mem;
                maps.slice_off_cap = slice_off_cap;
                maps.all_slabs = slabs_mem.cast::<Slab>();
                maps.slabs_cap = slabs_cap;
                maps.all_bitmaps = bitmaps_mem.cast::<AtomicU64>();
                maps.bitmaps_cap = bitmaps_cap;
                maps.all_segs = segs_mem.cast::<Segment>();
                maps.segs_cap = segs_cap;
                ARENA_BOUNDS.base.store(base_ptr, Ordering::Relaxed);
            }
            ARENA_BOUNDS.total_segs.store(nsegs, Ordering::Relaxed);
            ARENA_BOUNDS.arena_ok.store(true, Ordering::Release);
            return;
        }

        // SAFETY: Any non-null pointer was just mapped by `os_mmap_aligned` with its matching cap.
        unsafe {
            for (ptr, cap) in [
                (combined, combined_cap),
                (slabs_mem, slabs_cap),
                (bitmaps_mem, bitmaps_cap),
                (off_mem, slice_off_cap),
                (segs_mem, segs_cap),
            ] {
                if !ptr.is_null() {
                    libc::munmap(ptr.cast::<c_void>(), cap);
                }
            }
        }
    }
}

unsafe fn mprotect_grow(
    base: *mut u8,
    cur: &mut usize,
    needed: usize,
    cap: usize,
    thp: ThpPolicy,
) -> bool {
    let target = needed.min(cap);
    if target <= *cur {
        return true;
    }
    let len = target - *cur;
    // SAFETY: `base.add(*cur)..base.add(target)` lies inside our `PROT_NONE` reservation and is page-aligned.
    let ptr = unsafe { base.add(*cur).cast::<c_void>() };
    // SAFETY: Commits writable anonymous pages inside the reserved range.
    if unsafe { libc::mprotect(ptr, len, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
        return false;
    }
    crate::stats::stat!(on_mprotect, len);
    if thp == ThpPolicy::Hugepage && len >= SEG_SIZE && thp_2m_supported() {
        let thp_len = len & !SEG_MASK;
        // SAFETY: Advisory `MADV_HUGEPAGE` on a `SEG_SIZE`-aligned committed span.
        unsafe {
            libc::madvise(ptr, thp_len, libc::MADV_HUGEPAGE);
        }
        crate::stats::stat!(on_madv_hugepage, thp_len);
    } else if thp == ThpPolicy::Normal && need_nohugepage() {
        // SAFETY: Advisory `MADV_NOHUGEPAGE` keeps 4K metadata from faulting huge pages under `[always]`.
        unsafe {
            libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE);
        }
    }
    *cur = target;
    true
}

fn upgrade_metadata_thp_once(wm: &mut CommitWatermarks, maps: &ArenaMaps) {
    wm.meta_thp_upgraded = true;
    if !thp_2m_supported() {
        return;
    }
    crate::stats::stat!(on_meta_thp_upgrade);
    // SAFETY: Promotes already-committed 2 MiB metadata prefixes once heap reaches 512 MiB;
    // `all_slabs[0..2M]` covers the first 1 GiB of arena slab descriptors and is collapsed once.
    unsafe {
        if wm.sc_committed >= SEG_SIZE {
            libc::madvise(maps.combined_raw.cast::<c_void>(), SEG_SIZE, libc::MADV_HUGEPAGE);
            crate::stats::stat!(on_madv_hugepage, SEG_SIZE);
        }
        if wm.slabs_committed >= SEG_SIZE {
            let slabs_thp = wm.slabs_committed & !SEG_MASK;
            libc::madvise(maps.all_slabs.cast::<c_void>(), slabs_thp, libc::MADV_HUGEPAGE);
            crate::stats::stat!(on_madv_hugepage, slabs_thp);
            #[cfg_attr(
                not(feature = "stats"),
                expect(unused_variables, reason = "return code is only inspected by stats")
            )]
            let rc = libc::madvise(maps.all_slabs.cast::<c_void>(), SEG_SIZE, MADV_COLLAPSE);
            crate::stats::stat!(on_madv_collapse, rc == 0);
        }
    }
}

fn try_commit_to(
    wm: &mut CommitWatermarks,
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    target_segs: u32,
    ps: usize,
) -> bool {
    let target_slices = target_segs as usize * SLICES_PER_SEG;
    let use_meta_thp = target_segs >= META_THP_MIN_SEGS;
    let meta_gran = if use_meta_thp { SEG_SIZE } else { ps };
    let meta_thp = if use_meta_thp { ThpPolicy::Hugepage } else { ThpPolicy::Normal };

    // SAFETY: Caller holds `SEG_LOCK` and every table range lies inside its `PROT_NONE` reservation.
    unsafe {
        let class_bytes = round_up_pow2(target_slices, meta_gran).min(SEG_SIZE);
        if !mprotect_grow(maps.combined_raw, &mut wm.sc_committed, class_bytes, SEG_SIZE, meta_thp)
        {
            return false;
        }
        let off_bytes = round_up_pow2(target_slices, ps);
        if !mprotect_grow(
            maps.slice_off,
            &mut wm.so_committed,
            off_bytes,
            maps.slice_off_cap,
            ThpPolicy::Normal,
        ) {
            return false;
        }
        let slab_bytes = round_up_pow2(target_slices * size_of::<Slab>(), meta_gran);
        if !mprotect_grow(
            maps.all_slabs.cast::<u8>(),
            &mut wm.slabs_committed,
            slab_bytes,
            maps.slabs_cap,
            meta_thp,
        ) {
            return false;
        }
        let bitmap_bytes =
            round_up_pow2(target_slices * BITMAP_WORDS_PER_SLICE * size_of::<u64>(), ps);
        if !mprotect_grow(
            maps.all_bitmaps.cast::<u8>(),
            &mut wm.bitmaps_committed,
            bitmap_bytes,
            maps.bitmaps_cap,
            ThpPolicy::Normal,
        ) {
            return false;
        }
        let seg_bytes = round_up_pow2(target_segs as usize * size_of::<Segment>(), ps);
        if !mprotect_grow(
            maps.all_segs.cast::<u8>(),
            &mut wm.segs_committed,
            seg_bytes,
            maps.segs_cap,
            ThpPolicy::Normal,
        ) {
            return false;
        }
    }

    if use_meta_thp && !wm.meta_thp_upgraded {
        upgrade_metadata_thp_once(wm, maps);
    }

    let old_arena_off = (wm.committed_segs as usize) << SEG_SHIFT;
    let new_arena_off = (target_segs as usize) << SEG_SHIFT;
    let arena_len = new_arena_off - old_arena_off;
    let arena_ptr = base_ptr.wrapping_add(old_arena_off).cast::<c_void>();
    // SAFETY: `arena_ptr..arena_ptr + arena_len` is `SEG_SIZE`-aligned inside the reserved arena.
    if unsafe { libc::mprotect(arena_ptr, arena_len, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
        return false;
    }
    crate::stats::stat!(on_mprotect, arena_len);
    if need_nohugepage() {
        // SAFETY: Opt newly committed arena spans out of implicit `[always]` THP/mTHP;
        // `SlabThp` segments opt back in via `MADV_HUGEPAGE` on assignment in `segment.rs`.
        unsafe {
            libc::madvise(arena_ptr, arena_len, libc::MADV_NOHUGEPAGE);
        }
    }
    // Per-segment THP policy (`MADV_HUGEPAGE` vs 4 KiB) is applied on assignment in `segment.rs`.

    wm.committed_segs = target_segs;
    // Publish `committed_slices` last with `Release` after all backing metadata and arena pages are
    // `PROT_READ | PROT_WRITE`. Any thread freeing a live arena pointer already synchronized-with
    // the allocating thread that handed out that pointer, so `free_fast`'s `Relaxed` bounds loads
    // never outrun the metadata commit for a valid pointer.
    ARENA_BOUNDS.committed_slices.store(target_slices, Ordering::Release);
    true
}
