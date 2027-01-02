//! Optional zero-overhead-when-disabled (`feature = "stats"`) `#![no_std]` allocator telemetry.
//!
//! Call sites invoke `crate::stat!(event, args...)`, which compiles to nothing when
//! `feature = "stats"` is off. When compiled with `--features stats` and run with
//! `SIGMALLOC_STATS_PATH=/path/to/out.json`, writes a compact lock-free JSON report via
//! `.fini_array` at process exit containing OS syscall counts/bytes, slow-path & heuristic hit
//! counts, HWM segment/large RSS breakdown, non-zero per-class activity, and
//! `/proc/self/smaps_rollup` + `/proc/self/status` exit snapshots.

#[cfg(feature = "stats")]
macro_rules! stat {
    ($fn:ident $(, $arg:expr)* $(,)?) => {
        $crate::stats::$fn($($arg),*)
    };
}

#[cfg(not(feature = "stats"))]
macro_rules! stat {
    ($($tt:tt)*) => {};
}

pub(crate) use stat;

#[cfg(feature = "stats")]
mod imp {
    use core::cell::SyncUnsafeCell;
    use core::ffi::{c_char, c_int, c_void};
    use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use crate::classes::{CLASS_SIZES, NUM_CLASSES};
    use crate::os::NEXT_OWNER_ID;

    /// Classification of `DetachedPartial` slab adoption source.
    #[derive(Clone, Copy)]
    pub(crate) enum AdoptKind {
        OwnShard,
        LivePeer,
    }

    /// Classification of fresh segment commitment.
    #[derive(Clone, Copy)]
    pub(crate) enum SegFreshKind {
        Slab4K,
        SlabThp,
        Med4K,
    }

    /// Classification of empty/purged segment reuse.
    #[derive(Clone, Copy)]
    pub(crate) enum SegReuseKind {
        EmptyThp,
        PurgedThp,
        Purged4K,
        LazyPurge4K,
    }

    /// Classification of segment reclamation when a segment becomes fully free (`free_mask == u64::MAX`).
    #[derive(Clone, Copy)]
    pub(crate) enum SegFreePolicy {
        DeferThp,
        Defer4K,
    }

    /// Snapshot of segment counts captured under `SEG_LOCK` for lock-free HWM/exit reporting.
    #[derive(Clone, Copy)]
    pub(crate) struct SegSnapshot {
        pub active_thp: u32,
        pub active_4k: u32,
        pub active_slab: u32,
        pub empty_thp: u32,
        pub dirty_4k: u32,
        pub large_thp: u32,
        pub committed: u32,
        pub peak_rss_units: u32,
        pub peak_slab: u32,
        pub advanced_hwm: bool,
    }

    struct Stats {
        // Syscalls
        mmap_calls: AtomicU64,
        mmap_bytes: AtomicU64,
        munmap_calls: AtomicU64,
        munmap_bytes: AtomicU64,
        mprotect_calls: AtomicU64,
        mprotect_bytes: AtomicU64,
        madv_dontneed_calls: AtomicU64,
        madv_dontneed_bytes: AtomicU64,
        madv_hugepage_calls: AtomicU64,
        madv_hugepage_bytes: AtomicU64,
        madv_collapse_calls: AtomicU64,
        madv_collapse_ok: AtomicU64,

        // Path & heuristic counters
        tbin_refills: AtomicU64,
        tbin_flushes: AtomicU64,
        slab_direct_allocs: AtomicU64,
        slab_carves: AtomicU64,
        slab_adopt_own: AtomicU64,
        slab_adopt_live_peer: AtomicU64,
        slab_lockfree_retires: AtomicU64,
        med_alloc_thp: AtomicU64,
        med_alloc_4k: AtomicU64,
        dense_tier_hits: AtomicU64,
        heavy_zeroed_slab_hits: AtomicU64,
        med_grow_ok: AtomicU64,
        med_grow_fail: AtomicU64,
        realloc_retain_shrink: AtomicU64,
        realloc_actual_shrink: AtomicU64,
        large_alloc_thp: AtomicU64,
        large_alloc_4k: AtomicU64,
        large_frees: AtomicU64,

        // Segment lifecycle
        seg_fresh_4k_slab: AtomicU64,
        seg_fresh_thp_slab: AtomicU64,
        seg_fresh_med4k: AtomicU64,
        seg_reuse_empty_thp: AtomicU64,
        seg_reuse_purged_thp: AtomicU64,
        seg_reuse_purged_4k: AtomicU64,
        seg_lazy_purge_4k: AtomicU64,
        seg_defer_thp: AtomicU64,
        seg_defer_4k: AtomicU64,
        seg_drain_batches: AtomicU64,
        seg_drain_segs: AtomicU64,
        startup_collapse_segs: AtomicU64,
        meta_thp_upgrades: AtomicU64,

        // HWM & exit shadows (lock-free read at exit)
        peak_rss_units: AtomicU64,
        peak_slab_segs: AtomicU64,
        hwm_active_thp_segs: AtomicU64,
        hwm_active_4k_segs: AtomicU64,
        hwm_active_slab_segs: AtomicU64,
        hwm_empty_thp_segs: AtomicU64,
        hwm_dirty_4k_segs: AtomicU64,
        hwm_large_thp_segs: AtomicU64,
        hwm_committed_segs: AtomicU64,
        exit_active_thp_segs: AtomicU64,
        exit_active_4k_segs: AtomicU64,
        exit_active_slab_segs: AtomicU64,
        exit_empty_thp_segs: AtomicU64,
        exit_dirty_4k_segs: AtomicU64,
        exit_committed_segs: AtomicU64,
        cur_large_thp_bytes: AtomicU64,
        cur_large_4k_bytes: AtomicU64,
        peak_large_thp_bytes: AtomicU64,
        peak_large_4k_bytes: AtomicU64,

        // Per-class counters
        class_slab_carves: [AtomicU64; NUM_CLASSES],
        class_tbin_refills: [AtomicU64; NUM_CLASSES],
        class_peer_adopts: [AtomicU64; NUM_CLASSES],
    }

    const fn z() -> AtomicU64 {
        AtomicU64::new(0)
    }

    static STATS: Stats = Stats {
        mmap_calls: z(),
        mmap_bytes: z(),
        munmap_calls: z(),
        munmap_bytes: z(),
        mprotect_calls: z(),
        mprotect_bytes: z(),
        madv_dontneed_calls: z(),
        madv_dontneed_bytes: z(),
        madv_hugepage_calls: z(),
        madv_hugepage_bytes: z(),
        madv_collapse_calls: z(),
        madv_collapse_ok: z(),
        tbin_refills: z(),
        tbin_flushes: z(),
        slab_direct_allocs: z(),
        slab_carves: z(),
        slab_adopt_own: z(),
        slab_adopt_live_peer: z(),
        slab_lockfree_retires: z(),
        med_alloc_thp: z(),
        med_alloc_4k: z(),
        dense_tier_hits: z(),
        heavy_zeroed_slab_hits: z(),
        med_grow_ok: z(),
        med_grow_fail: z(),
        realloc_retain_shrink: z(),
        realloc_actual_shrink: z(),
        large_alloc_thp: z(),
        large_alloc_4k: z(),
        large_frees: z(),
        seg_fresh_4k_slab: z(),
        seg_fresh_thp_slab: z(),
        seg_fresh_med4k: z(),
        seg_reuse_empty_thp: z(),
        seg_reuse_purged_thp: z(),
        seg_reuse_purged_4k: z(),
        seg_lazy_purge_4k: z(),
        seg_defer_thp: z(),
        seg_defer_4k: z(),
        seg_drain_batches: z(),
        seg_drain_segs: z(),
        startup_collapse_segs: z(),
        meta_thp_upgrades: z(),
        peak_rss_units: z(),
        peak_slab_segs: z(),
        hwm_active_thp_segs: z(),
        hwm_active_4k_segs: z(),
        hwm_active_slab_segs: z(),
        hwm_empty_thp_segs: z(),
        hwm_dirty_4k_segs: z(),
        hwm_large_thp_segs: z(),
        hwm_committed_segs: z(),
        exit_active_thp_segs: z(),
        exit_active_4k_segs: z(),
        exit_active_slab_segs: z(),
        exit_empty_thp_segs: z(),
        exit_dirty_4k_segs: z(),
        exit_committed_segs: z(),
        cur_large_thp_bytes: z(),
        cur_large_4k_bytes: z(),
        peak_large_thp_bytes: z(),
        peak_large_4k_bytes: z(),
        class_slab_carves: [const { AtomicU64::new(0) }; NUM_CLASSES],
        class_tbin_refills: [const { AtomicU64::new(0) }; NUM_CLASSES],
        class_peer_adopts: [const { AtomicU64::new(0) }; NUM_CLASSES],
    };

    struct ProcBuf(SyncUnsafeCell<[u8; 4096]>);
    static PROC_BUF: ProcBuf = ProcBuf(SyncUnsafeCell::new([0; 4096]));
    static DUMP_ONCE: AtomicBool = AtomicBool::new(false);

    #[inline]
    fn inc(a: &AtomicU64) {
        a.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn add(a: &AtomicU64, v: u64) {
        a.fetch_add(v, Ordering::Relaxed);
    }

    pub(crate) fn on_mmap(bytes: usize) {
        inc(&STATS.mmap_calls);
        add(&STATS.mmap_bytes, bytes as u64);
    }

    pub(crate) fn on_munmap(bytes: usize) {
        inc(&STATS.munmap_calls);
        add(&STATS.munmap_bytes, bytes as u64);
    }

    pub(crate) fn on_mprotect(bytes: usize) {
        inc(&STATS.mprotect_calls);
        add(&STATS.mprotect_bytes, bytes as u64);
    }

    pub(crate) fn on_madv_dontneed(bytes: usize) {
        inc(&STATS.madv_dontneed_calls);
        add(&STATS.madv_dontneed_bytes, bytes as u64);
    }

    pub(crate) fn on_madv_hugepage(bytes: usize) {
        inc(&STATS.madv_hugepage_calls);
        add(&STATS.madv_hugepage_bytes, bytes as u64);
    }

    pub(crate) fn on_madv_collapse(ok: bool) {
        inc(&STATS.madv_collapse_calls);
        if ok {
            inc(&STATS.madv_collapse_ok);
        }
    }

    pub(crate) fn on_tbin_refill(ci: usize) {
        inc(&STATS.tbin_refills);
        if ci < NUM_CLASSES {
            inc(&STATS.class_tbin_refills[ci]);
        }
    }

    pub(crate) fn on_tbin_flush() {
        inc(&STATS.tbin_flushes);
    }

    pub(crate) fn on_slab_direct_alloc() {
        inc(&STATS.slab_direct_allocs);
    }

    pub(crate) fn on_slab_carve(ci: usize) {
        inc(&STATS.slab_carves);
        if ci < NUM_CLASSES {
            inc(&STATS.class_slab_carves[ci]);
        }
    }

    pub(crate) fn on_slab_adopt(ci: usize, kind: AdoptKind) {
        match kind {
            AdoptKind::OwnShard => inc(&STATS.slab_adopt_own),
            AdoptKind::LivePeer => {
                inc(&STATS.slab_adopt_live_peer);
                if ci < NUM_CLASSES {
                    inc(&STATS.class_peer_adopts[ci]);
                }
            }
        }
    }

    pub(crate) fn on_slab_lockfree_retire() {
        inc(&STATS.slab_lockfree_retires);
    }

    pub(crate) fn on_med_alloc_4k() {
        inc(&STATS.med_alloc_4k);
    }

    pub(crate) fn on_med_alloc_thp() {
        inc(&STATS.med_alloc_thp);
    }

    pub(crate) fn on_dense_tier_hit() {
        inc(&STATS.dense_tier_hits);
    }

    pub(crate) fn on_heavy_zeroed_slab_hit() {
        inc(&STATS.heavy_zeroed_slab_hits);
    }

    pub(crate) fn on_med_grow_ok() {
        inc(&STATS.med_grow_ok);
    }

    pub(crate) fn on_med_grow_fail() {
        inc(&STATS.med_grow_fail);
    }

    pub(crate) fn on_realloc_retain_shrink() {
        inc(&STATS.realloc_retain_shrink);
    }

    pub(crate) fn on_realloc_actual_shrink() {
        inc(&STATS.realloc_actual_shrink);
    }

    pub(crate) fn on_large_alloc_thp(bytes: usize) {
        inc(&STATS.large_alloc_thp);
        let cur =
            STATS.cur_large_thp_bytes.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
        STATS.peak_large_thp_bytes.fetch_max(cur, Ordering::Relaxed);
    }

    pub(crate) fn on_large_alloc_4k(bytes: usize) {
        inc(&STATS.large_alloc_4k);
        let cur =
            STATS.cur_large_4k_bytes.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
        STATS.peak_large_4k_bytes.fetch_max(cur, Ordering::Relaxed);
    }

    pub(crate) fn on_large_free_thp(bytes: usize) {
        inc(&STATS.large_frees);
        STATS.cur_large_thp_bytes.fetch_sub(bytes as u64, Ordering::Relaxed);
    }

    pub(crate) fn on_large_free_4k(bytes: usize) {
        inc(&STATS.large_frees);
        STATS.cur_large_4k_bytes.fetch_sub(bytes as u64, Ordering::Relaxed);
    }

    pub(crate) fn on_seg_fresh(kind: SegFreshKind) {
        match kind {
            SegFreshKind::Slab4K => inc(&STATS.seg_fresh_4k_slab),
            SegFreshKind::SlabThp => inc(&STATS.seg_fresh_thp_slab),
            SegFreshKind::Med4K => inc(&STATS.seg_fresh_med4k),
        }
    }

    pub(crate) fn on_seg_reuse(kind: SegReuseKind) {
        match kind {
            SegReuseKind::EmptyThp => inc(&STATS.seg_reuse_empty_thp),
            SegReuseKind::PurgedThp => inc(&STATS.seg_reuse_purged_thp),
            SegReuseKind::Purged4K => inc(&STATS.seg_reuse_purged_4k),
            SegReuseKind::LazyPurge4K => inc(&STATS.seg_lazy_purge_4k),
        }
    }

    pub(crate) fn on_seg_free_policy(policy: SegFreePolicy) {
        match policy {
            SegFreePolicy::DeferThp => inc(&STATS.seg_defer_thp),
            SegFreePolicy::Defer4K => inc(&STATS.seg_defer_4k),
        }
    }

    pub(crate) fn on_seg_drain(count: usize) {
        inc(&STATS.seg_drain_batches);
        add(&STATS.seg_drain_segs, count as u64);
    }

    pub(crate) fn on_startup_collapse(count: usize) {
        add(&STATS.startup_collapse_segs, count as u64);
    }

    pub(crate) fn on_meta_thp_upgrade() {
        inc(&STATS.meta_thp_upgrades);
    }

    pub(crate) fn record_seg_snapshot(snap: SegSnapshot) {
        STATS.exit_active_thp_segs.store(u64::from(snap.active_thp), Ordering::Relaxed);
        STATS.exit_active_4k_segs.store(u64::from(snap.active_4k), Ordering::Relaxed);
        STATS.exit_active_slab_segs.store(u64::from(snap.active_slab), Ordering::Relaxed);
        STATS.exit_empty_thp_segs.store(u64::from(snap.empty_thp), Ordering::Relaxed);
        STATS.exit_dirty_4k_segs.store(u64::from(snap.dirty_4k), Ordering::Relaxed);
        STATS.exit_committed_segs.store(u64::from(snap.committed), Ordering::Relaxed);
        STATS.peak_rss_units.store(u64::from(snap.peak_rss_units), Ordering::Relaxed);
        STATS.peak_slab_segs.store(u64::from(snap.peak_slab), Ordering::Relaxed);
        if snap.advanced_hwm {
            STATS.hwm_active_thp_segs.store(u64::from(snap.active_thp), Ordering::Relaxed);
            STATS.hwm_active_4k_segs.store(u64::from(snap.active_4k), Ordering::Relaxed);
            STATS.hwm_active_slab_segs.store(u64::from(snap.active_slab), Ordering::Relaxed);
            STATS.hwm_empty_thp_segs.store(u64::from(snap.empty_thp), Ordering::Relaxed);
            STATS.hwm_dirty_4k_segs.store(u64::from(snap.dirty_4k), Ordering::Relaxed);
            STATS.hwm_large_thp_segs.store(u64::from(snap.large_thp), Ordering::Relaxed);
            STATS.hwm_committed_segs.store(u64::from(snap.committed), Ordering::Relaxed);
        }
    }

    // === Stack-buffered `#![no_std]` JSON writer ===

    struct JsonWriter {
        fd: c_int,
        buf: [u8; 512],
        len: usize,
    }

    impl JsonWriter {
        fn new(fd: c_int) -> Self {
            Self { fd, buf: [0; 512], len: 0 }
        }

        fn flush(&mut self) {
            if self.len > 0 {
                let mut off = 0usize;
                while off < self.len {
                    // SAFETY: `self.buf[off..self.len]` is initialized and `self.fd` is open.
                    let n = unsafe {
                        libc::write(
                            self.fd,
                            self.buf.as_ptr().add(off).cast::<c_void>(),
                            self.len - off,
                        )
                    };
                    if n <= 0 {
                        break;
                    }
                    off += n as usize;
                }
                self.len = 0;
            }
        }

        fn push_bytes(&mut self, data: &[u8]) {
            for &b in data {
                if self.len == self.buf.len() {
                    self.flush();
                }
                self.buf[self.len] = b;
                self.len += 1;
            }
        }

        fn push_str(&mut self, s: &str) {
            self.push_bytes(s.as_bytes());
        }

        fn push_u64(&mut self, mut v: u64) {
            let mut tmp = [0u8; 20];
            let mut i = tmp.len();
            if v == 0 {
                self.push_bytes(b"0");
                return;
            }
            while v > 0 {
                i -= 1;
                tmp[i] = b'0' + (v % 10) as u8;
                v /= 10;
            }
            self.push_bytes(&tmp[i..]);
        }

        fn kv(&mut self, first: &mut bool, key: &str, val: u64) {
            if !*first {
                self.push_bytes(b",");
            }
            *first = false;
            self.push_bytes(b"\"");
            self.push_str(key);
            self.push_bytes(b"\":");
            self.push_u64(val);
        }
    }

    fn read_proc_file(path: *const c_char, dst: &mut [u8]) -> usize {
        // SAFETY: `path` is a static NUL-terminated C string.
        let fd = unsafe { libc::open(path, libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return 0;
        }
        let mut total = 0usize;
        while total < dst.len() {
            // SAFETY: `dst[total..]` is valid writable memory and `fd` is open.
            let n = unsafe {
                libc::read(fd, dst.as_mut_ptr().add(total).cast::<c_void>(), dst.len() - total)
            };
            if n <= 0 {
                break;
            }
            total += n as usize;
        }
        // SAFETY: `fd` was opened above.
        unsafe {
            libc::close(fd);
        }
        total
    }

    fn parse_proc_u64(data: &[u8], prefix: &[u8]) -> u64 {
        let mut i = 0usize;
        while i < data.len() {
            let line_start = i;
            while i < data.len() && data[i] != b'\n' {
                i += 1;
            }
            let line = &data[line_start..i];
            if i < data.len() {
                i += 1;
            }
            if line.len() > prefix.len() && &line[..prefix.len()] == prefix {
                let mut j = prefix.len();
                while j < line.len() && (line[j] == b' ' || line[j] == b'\t') {
                    j += 1;
                }
                let mut val = 0u64;
                while j < line.len() && line[j].is_ascii_digit() {
                    val = val.saturating_mul(10).saturating_add(u64::from(line[j] - b'0'));
                    j += 1;
                }
                return val;
            }
        }
        0
    }

    fn load(a: &AtomicU64) -> u64 {
        a.load(Ordering::Relaxed)
    }

    fn write_syscalls(w: &mut JsonWriter) {
        w.push_str(",\"syscalls\":{");
        let mut f = true;
        w.kv(&mut f, "mmap_calls", load(&STATS.mmap_calls));
        w.kv(&mut f, "mmap_bytes", load(&STATS.mmap_bytes));
        w.kv(&mut f, "munmap_calls", load(&STATS.munmap_calls));
        w.kv(&mut f, "munmap_bytes", load(&STATS.munmap_bytes));
        w.kv(&mut f, "mprotect_calls", load(&STATS.mprotect_calls));
        w.kv(&mut f, "mprotect_bytes", load(&STATS.mprotect_bytes));
        w.kv(&mut f, "madv_dontneed_calls", load(&STATS.madv_dontneed_calls));
        w.kv(&mut f, "madv_dontneed_bytes", load(&STATS.madv_dontneed_bytes));
        w.kv(&mut f, "madv_hugepage_calls", load(&STATS.madv_hugepage_calls));
        w.kv(&mut f, "madv_hugepage_bytes", load(&STATS.madv_hugepage_bytes));
        w.kv(&mut f, "madv_collapse_calls", load(&STATS.madv_collapse_calls));
        w.kv(&mut f, "madv_collapse_ok", load(&STATS.madv_collapse_ok));
        w.push_bytes(b"}");
    }

    fn write_paths(w: &mut JsonWriter) {
        w.push_str(",\"paths\":{");
        let mut f = true;
        w.kv(&mut f, "tbin_refills", load(&STATS.tbin_refills));
        w.kv(&mut f, "tbin_flushes", load(&STATS.tbin_flushes));
        w.kv(&mut f, "slab_direct_allocs", load(&STATS.slab_direct_allocs));
        w.kv(&mut f, "slab_carves", load(&STATS.slab_carves));
        w.kv(&mut f, "slab_adopt_own", load(&STATS.slab_adopt_own));
        w.kv(&mut f, "slab_adopt_live_peer", load(&STATS.slab_adopt_live_peer));
        w.kv(&mut f, "slab_lockfree_retires", load(&STATS.slab_lockfree_retires));
        w.kv(&mut f, "med_alloc_thp", load(&STATS.med_alloc_thp));
        w.kv(&mut f, "med_alloc_4k", load(&STATS.med_alloc_4k));
        w.kv(&mut f, "dense_tier_hits", load(&STATS.dense_tier_hits));
        w.kv(&mut f, "heavy_zeroed_slab_hits", load(&STATS.heavy_zeroed_slab_hits));
        w.kv(&mut f, "med_grow_ok", load(&STATS.med_grow_ok));
        w.kv(&mut f, "med_grow_fail", load(&STATS.med_grow_fail));
        w.kv(&mut f, "realloc_retain_shrink", load(&STATS.realloc_retain_shrink));
        w.kv(&mut f, "realloc_actual_shrink", load(&STATS.realloc_actual_shrink));
        w.kv(&mut f, "large_alloc_thp", load(&STATS.large_alloc_thp));
        w.kv(&mut f, "large_alloc_4k", load(&STATS.large_alloc_4k));
        w.kv(&mut f, "large_frees", load(&STATS.large_frees));
        w.push_bytes(b"}");
    }

    fn write_segments_and_hwm(w: &mut JsonWriter) {
        w.push_str(",\"segments\":{");
        let mut f = true;
        w.kv(&mut f, "fresh_4k_slab", load(&STATS.seg_fresh_4k_slab));
        w.kv(&mut f, "fresh_thp_slab", load(&STATS.seg_fresh_thp_slab));
        w.kv(&mut f, "fresh_med4k", load(&STATS.seg_fresh_med4k));
        w.kv(&mut f, "reuse_empty_thp", load(&STATS.seg_reuse_empty_thp));
        w.kv(&mut f, "reuse_purged_thp", load(&STATS.seg_reuse_purged_thp));
        w.kv(&mut f, "reuse_purged_4k", load(&STATS.seg_reuse_purged_4k));
        w.kv(&mut f, "lazy_purge_4k", load(&STATS.seg_lazy_purge_4k));
        w.kv(&mut f, "defer_thp", load(&STATS.seg_defer_thp));
        w.kv(&mut f, "defer_4k", load(&STATS.seg_defer_4k));
        w.kv(&mut f, "drain_batches", load(&STATS.seg_drain_batches));
        w.kv(&mut f, "drain_segs", load(&STATS.seg_drain_segs));
        w.kv(&mut f, "startup_collapse_segs", load(&STATS.startup_collapse_segs));
        w.kv(&mut f, "meta_thp_upgrades", load(&STATS.meta_thp_upgrades));

        w.push_str("},\"hwm\":{");
        f = true;
        w.kv(&mut f, "peak_rss_units", load(&STATS.peak_rss_units));
        w.kv(&mut f, "peak_slab_segs", load(&STATS.peak_slab_segs));
        w.kv(&mut f, "active_thp_segs", load(&STATS.hwm_active_thp_segs));
        w.kv(&mut f, "active_4k_segs", load(&STATS.hwm_active_4k_segs));
        w.kv(&mut f, "active_slab_segs", load(&STATS.hwm_active_slab_segs));
        w.kv(&mut f, "empty_thp_segs", load(&STATS.hwm_empty_thp_segs));
        w.kv(&mut f, "dirty_4k_segs", load(&STATS.hwm_dirty_4k_segs));
        w.kv(&mut f, "large_thp_segs", load(&STATS.hwm_large_thp_segs));
        w.kv(&mut f, "committed_segs", load(&STATS.hwm_committed_segs));
        w.kv(&mut f, "peak_large_thp_bytes", load(&STATS.peak_large_thp_bytes));
        w.kv(&mut f, "peak_large_4k_bytes", load(&STATS.peak_large_4k_bytes));

        w.push_str("},\"exit_segs\":{");
        f = true;
        w.kv(&mut f, "active_thp_segs", load(&STATS.exit_active_thp_segs));
        w.kv(&mut f, "active_4k_segs", load(&STATS.exit_active_4k_segs));
        w.kv(&mut f, "active_slab_segs", load(&STATS.exit_active_slab_segs));
        w.kv(&mut f, "empty_thp_segs", load(&STATS.exit_empty_thp_segs));
        w.kv(&mut f, "dirty_4k_segs", load(&STATS.exit_dirty_4k_segs));
        w.kv(&mut f, "committed_segs", load(&STATS.exit_committed_segs));
        w.push_bytes(b"}");
    }

    fn write_proc_and_classes(w: &mut JsonWriter, buf: &mut [u8; 4096]) {
        let smaps_n = read_proc_file(c"/proc/self/smaps_rollup".as_ptr(), buf);
        let smaps = &buf[..smaps_n];
        let smaps_resident_kb = parse_proc_u64(smaps, b"Rss:");
        let smaps_proportional_kb = parse_proc_u64(smaps, b"Pss:");
        let smaps_priv_dirty_kb = parse_proc_u64(smaps, b"Private_Dirty:");
        let smaps_anon_huge_kb = parse_proc_u64(smaps, b"AnonHugePages:");
        let smaps_lazy_free_kb = parse_proc_u64(smaps, b"LazyFree:");

        let status_n = read_proc_file(c"/proc/self/status".as_ptr(), buf);
        let status = &buf[..status_n];
        let vm_hwm_kb = parse_proc_u64(status, b"VmHWM:");
        let vm_rss_kb = parse_proc_u64(status, b"VmRSS:");
        let rss_anon_kb = parse_proc_u64(status, b"RssAnon:");
        let vol_cs = parse_proc_u64(status, b"voluntary_ctxt_switches:");
        let nonvol_cs = parse_proc_u64(status, b"nonvoluntary_ctxt_switches:");

        w.push_str(",\"proc_exit\":{");
        let mut f = true;
        w.kv(&mut f, "vm_hwm_kb", vm_hwm_kb);
        w.kv(&mut f, "vm_rss_kb", vm_rss_kb);
        w.kv(&mut f, "rss_anon_kb", rss_anon_kb);
        w.kv(&mut f, "smaps_rss_kb", smaps_resident_kb);
        w.kv(&mut f, "smaps_pss_kb", smaps_proportional_kb);
        w.kv(&mut f, "smaps_priv_dirty_kb", smaps_priv_dirty_kb);
        w.kv(&mut f, "smaps_anon_huge_kb", smaps_anon_huge_kb);
        w.kv(&mut f, "smaps_lazy_free_kb", smaps_lazy_free_kb);
        w.kv(&mut f, "voluntary_ctxt_switches", vol_cs);
        w.kv(&mut f, "nonvoluntary_ctxt_switches", nonvol_cs);

        w.push_str("},\"classes\":[");
        let mut first_cls = true;
        for ci in 0..NUM_CLASSES {
            let carves = load(&STATS.class_slab_carves[ci]);
            let refills = load(&STATS.class_tbin_refills[ci]);
            let adopts = load(&STATS.class_peer_adopts[ci]);
            if carves == 0 && refills == 0 && adopts == 0 {
                continue;
            }
            if !first_cls {
                w.push_bytes(b",");
            }
            first_cls = false;
            w.push_str("{\"ci\":");
            w.push_u64(ci as u64);
            w.push_str(",\"size\":");
            w.push_u64(u64::from(CLASS_SIZES[ci]));
            w.push_str(",\"carves\":");
            w.push_u64(carves);
            w.push_str(",\"refills\":");
            w.push_u64(refills);
            w.push_str(",\"peer_adopts\":");
            w.push_u64(adopts);
            w.push_bytes(b"}");
        }
        w.push_bytes(b"]");
    }

    extern "C" fn dump_stats_on_exit() {
        if DUMP_ONCE.swap(true, Ordering::AcqRel) {
            return;
        }
        // SAFETY: Static NUL-terminated env var name; `getenv` does not allocate.
        let path = unsafe { libc::getenv(c"SIGMALLOC_STATS_PATH".as_ptr()) };
        // SAFETY: Non-null `path` points to a NUL-terminated env string.
        if path.is_null() || unsafe { *path } == 0 {
            return;
        }
        // SAFETY: `path` is a valid NUL-terminated C string from `getenv`.
        let fd = unsafe {
            libc::open(
                path,
                libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
                0o644,
            )
        };
        if fd < 0 {
            return;
        }

        // SAFETY: Exclusive access guaranteed by `DUMP_ONCE.swap(true)`.
        let buf = unsafe { &mut *PROC_BUF.0.get() };
        let mut w = JsonWriter::new(fd);
        w.push_str("{\"threads\":");
        w.push_u64(NEXT_OWNER_ID.load(Ordering::Relaxed).saturating_sub(1) as u64);
        write_syscalls(&mut w);
        write_paths(&mut w);
        write_segments_and_hwm(&mut w);
        write_proc_and_classes(&mut w, buf);
        w.push_str("}\n");
        w.flush();

        // SAFETY: `fd` was opened above.
        unsafe {
            libc::close(fd);
        }
    }

    #[used]
    #[unsafe(link_section = ".fini_array")]
    static SIGMALLOC_STATS_FINI: extern "C" fn() = dump_stats_on_exit;
}

#[cfg(feature = "stats")]
pub(crate) use imp::{
    AdoptKind, SegFreePolicy, SegFreshKind, SegReuseKind, SegSnapshot, on_dense_tier_hit,
    on_heavy_zeroed_slab_hit, on_large_alloc_4k, on_large_alloc_thp, on_large_free_4k,
    on_large_free_thp, on_madv_collapse, on_madv_dontneed, on_madv_hugepage, on_med_alloc_4k,
    on_med_alloc_thp, on_med_grow_fail, on_med_grow_ok, on_meta_thp_upgrade, on_mmap, on_mprotect,
    on_munmap, on_realloc_actual_shrink, on_realloc_retain_shrink, on_seg_drain,
    on_seg_free_policy, on_seg_fresh, on_seg_reuse, on_slab_adopt, on_slab_carve,
    on_slab_direct_alloc, on_slab_lockfree_retire, on_startup_collapse, on_tbin_flush,
    on_tbin_refill, record_seg_snapshot,
};
