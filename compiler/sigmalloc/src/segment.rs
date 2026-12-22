//! Segment allocator for 2 MiB THP slab segments and 4 KiB sparse medium segments.
//!
//! Combines exact longest-free-run `FillBins` (`u64` `tzcnt` over `1..=63` slice runs),
//! 2:1 weighted HWM deferral (`peak_rss_units = 2 * THP + 4K`) with allocation-time slack caps
//! (plus explicit `malloc_trim` purging), and an adaptive 4 KiB startup slab prefix with
//! heavy-build (`>= 256 MiB`) `MADV_COLLAPSE`.

use core::cell::SyncUnsafeCell;
use core::ffi::c_void;
use core::ops::Range;
use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::classes::{
    CALLOC_HEAVY_MAX_THP_BYTES, CALLOC_HEAVY_THP_MIN_SEGS, CALLOC_MED4K_MAX_THP_BYTES,
    CLASS_MEDIUM, DIRTY_EMPTY_4K_CAP, DRAIN_BATCH_CAP, EFF_SHARDS, EMPTY_THP_CAP_LARGE,
    EMPTY_THP_CAP_SMALL, EMPTY_THP_LARGE_MIN_SEGS, SEG_SHIFT, SEG_SIZE, SLAB_THP_DENSE_MIN_SEGS,
    SLAB_THP_STARTUP_SEGS, SLICE_SHIFT, SLICES_PER_SEG, STARTUP_COLLAPSE_SEGS,
    WORKER_SHARD_EXPAND_SEGS,
};
use crate::large::LARGE_THP_SEGS;
use crate::os::{
    ARENA_BOUNDS, AlignedMutex, ArenaMaps, CommitWatermarks, ErrnoGuard, MADV_COLLAPSE, arena_maps,
    commit_segments_locked, ensure_arena_init, slice_class_ptr, thp_2m_supported,
};
use crate::slab::SlabPtr;

/// Allocation origin controlling 4 KiB `Med4K` vs 2 MiB THP placement.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SliceOrigin {
    Ordinary,
    Zeroed,
}

/// Backing page policy of a segment.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum SegKind {
    Slab4K = 0,
    SlabThp = 1,
    Med4K = 2,
}

/// `Segment::bin` value of a segment linked in no fill bin.
const BIN_NONE: u8 = 0;
const NO_FIT: u8 = 0xFF;
/// Shard reserved for `Med4K` segments; slab segments use shards `1..EFF_SHARDS`.
const MED4K_SHARD: usize = 0;

#[repr(C, align(64))]
pub(crate) struct Segment {
    free_mask: u64,
    /// Never-written slices; meaningful only for bits also set in `free_mask`.
    virgin_mask: u64,
    seg_prev: *mut Segment,
    seg_next: *mut Segment,
    seg_idx: u32,
    /// Longest free run while linked in `bins[home_shard]`, else `BIN_NONE`.
    bin: u8,
    kind: SegKind,
    home_shard: u8,
}

const _: () = assert!(size_of::<Segment>() == 64);

/// Serializes outside-`SEG_LOCK` `MADV_DONTNEED` purge batches and participates in `pthread_atfork`
/// ahead of `SEG_LOCK` so `fork()` can never observe detached in-flight segments.
pub(crate) static PURGE_LOCK: AlignedMutex = AlignedMutex::new();
pub(crate) static SEG_LOCK: AlignedMutex = AlignedMutex::new();

pub(crate) static NEXT_THREAD_ORDINAL: AtomicU32 = AtomicU32::new(0);
static PEAK_SLAB_SEGS_PUB: AtomicU32 = AtomicU32::new(0);

// === Public helpers ===

#[inline]
fn compute_eff_home(home: usize, peak_slab_segs: u32) -> usize {
    if home <= 1 {
        1
    } else if peak_slab_segs < WORKER_SHARD_EXPAND_SEGS {
        2
    } else {
        2 + ((home - 2) & 3)
    }
}

/// Returns the maximum zeroed allocation size served from slab classes before routing to `Med4K`.
#[inline]
pub(crate) fn max_zeroed_slab_bytes() -> usize {
    if PEAK_SLAB_SEGS_PUB.load(Ordering::Relaxed) >= CALLOC_HEAVY_THP_MIN_SEGS {
        CALLOC_HEAVY_MAX_THP_BYTES
    } else {
        CALLOC_MED4K_MAX_THP_BYTES
    }
}

/// Drains deferred empty segments that no longer fit under the peak, for example after
/// `alloc_large` added a THP mapping to `LARGE_THP_SEGS`.
#[cold]
pub(crate) fn seg_drain_slack() {
    if ARENA_BOUNDS.arena_ok.load(Ordering::Acquire) {
        drain_cached(SegState::advance_peak);
    }
}

/// Purges all cached empty THP and dirty empty 4K segments via `MADV_DONTNEED`.
///
/// Called by C `malloc_trim`; returns `true` only if at least one `MADV_DONTNEED` succeeded.
#[cold]
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
pub(crate) fn seg_trim_empty() -> bool {
    ARENA_BOUNDS.arena_ok.load(Ordering::Acquire) && drain_cached(|_| (0, false))
}

// === Primary segment allocation, medium growth, and free entry points ===

pub(crate) fn seg_alloc_slices_aff(
    need: u8,
    ci_tag: u8,
    mut cur_seg_idx: Option<&mut u32>,
    home: usize,
    origin: SliceOrigin,
) -> Option<(SlabPtr, bool)> {
    if !ensure_arena_init() {
        return None;
    }
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);

    loop {
        SEG_LOCK.lock();
        // SAFETY: `SEG_LOCK` serializes `SEG_STATE`, `all_segs`, `slice_off`, `slice_class`, and
        // slice-carving writes to newly carved `all_slabs` descriptors.
        let outcome = unsafe {
            let st = &mut *SEG_STATE.get();
            let maps = arena_maps();
            let eff_home = compute_eff_home(home, st.peak_slab_segs);

            let selection = if origin == SliceOrigin::Zeroed {
                select_med4k_segment_locked(st, maps, base_ptr, need)
            } else {
                let hint = cur_seg_idx.as_deref().copied();
                select_slab_segment_locked(st, maps, base_ptr, need, hint, eff_home)
            };
            match selection {
                Select::Found(seg) => {
                    let req = CarveReq { need, ci_tag, home: eff_home };
                    let outcome =
                        finalize_carve_locked(st, maps, base_ptr, seg, req, &mut cur_seg_idx);
                    SEG_LOCK.unlock();
                    Some(outcome)
                }
                Select::NeedPurge4K { kind, home } => {
                    SEG_LOCK.unlock();
                    let req = CarveReq { need, ci_tag, home };
                    purge_one_dirty_4k_or_carve(base_ptr, req, &mut cur_seg_idx, kind)
                }
                Select::Oom => {
                    SEG_LOCK.unlock();
                    return None;
                }
            }
        };

        let Some(outcome) = outcome else {
            continue;
        };
        if outcome.need_drain {
            drain_cached(SegState::advance_peak);
        }
        if outcome.col_cnt > 0 {
            // SAFETY: Every index in `outcome.col_idxs[..outcome.col_cnt]` is a committed 2 MiB arena segment.
            unsafe { collapse_segs_outside_lock(base_ptr, &outcome.col_idxs[..outcome.col_cnt]) };
        }
        return Some(outcome.carved);
    }
}

pub(crate) unsafe fn seg_try_grow_medium(slab: SlabPtr, new_slices: u8) -> bool {
    // SAFETY: `slab` is a live `CLASS_MEDIUM` slab descriptor; caller ensures `new_slices > old_n`.
    let (gslice, old_n) = unsafe { (slab.global_slice(), slab.num_slices()) };
    debug_assert!(new_slices > old_n);
    let start = (gslice & 63) as u8;
    if usize::from(start) + usize::from(new_slices) > SLICES_PER_SEG {
        return false;
    }
    let ebits = mask_range(start + old_n, new_slices - old_n);

    SEG_LOCK.lock();
    // SAFETY: Protected by `SEG_LOCK`.
    unsafe {
        let st = &mut *SEG_STATE.get();
        let maps = arena_maps();
        let seg = maps.all_segs.add((gslice >> 6) as usize);
        let fits = ((*seg).free_mask & ebits) == ebits;
        if fits {
            seg_unlink(st, seg);
            (*seg).free_mask &= !ebits;
            seg_link(st, seg, LinkOrder::Head);
            let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
            tag_slices(maps, base_ptr, gslice, old_n..new_slices, CLASS_MEDIUM);
            slab.set_slice_and_cnt(gslice, new_slices);
            slab.set_block_size((usize::from(new_slices) << SLICE_SHIFT) as u32);
        }
        SEG_LOCK.unlock();
        fits
    }
}

pub(crate) unsafe fn seg_free_slices(gslice: u32, count: u8) {
    let rbits = mask_range((gslice & 63) as u8, count);

    SEG_LOCK.lock();
    // SAFETY: Protected by `SEG_LOCK`.
    unsafe {
        let st = &mut *SEG_STATE.get();
        let seg = arena_maps().all_segs.add((gslice >> 6) as usize);
        let kind = (*seg).kind;
        seg_unlink(st, seg);
        (*seg).free_mask |= rbits;
        (*seg).virgin_mask &= !rbits;

        if (*seg).free_mask == u64::MAX {
            st.deactivate(kind);
            if kind == SegKind::SlabThp {
                st.empty_thp.push(seg);
                crate::stats::stat!(on_seg_free_policy, crate::stats::SegFreePolicy::DeferThp);
            } else {
                st.dirty_empty_4k.push(seg);
                crate::stats::stat!(on_seg_free_policy, crate::stats::SegFreePolicy::Defer4K);
            }
            record_seg_stats(st, false);
        } else {
            let order = if kind == SegKind::Med4K { LinkOrder::Head } else { LinkOrder::Tail };
            seg_link(st, seg, order);
        }
        SEG_LOCK.unlock();
    }
}

// === Pure safe bitmask core ===

/// Returns `(start, len)` of the lowest run of set bits in non-zero `word`, and `word` without it.
///
/// Adding the lowest set bit carries through that run and leaves every higher run unchanged.
#[inline]
const fn split_lowest_run(word: u64) -> (u8, u8, u64) {
    let carried = word.wrapping_add(word.isolate_lowest_one());
    let start = word.trailing_zeros();
    let len = carried.trailing_zeros() - start;
    (start as u8, len as u8, word & carried)
}

#[inline]
const fn compute_max_run(mut word: u64) -> u8 {
    let mut best = 0u8;
    while word != 0 {
        let (_, run, rest) = split_lowest_run(word);
        if run > best {
            best = run;
        }
        word = rest;
    }
    best
}

/// Finds the shortest contiguous run of set bits `>= need` in `word` (exact best-fit), or `NO_FIT`.
#[inline(never)]
const fn find_best_fit_slices(mut word: u64, need: u8) -> u8 {
    let mut best_start = NO_FIT;
    let mut best_len = 65u8;
    while word != 0 && best_len != need {
        let (start, run, rest) = split_lowest_run(word);
        if run >= need && run < best_len {
            best_len = run;
            best_start = start;
        }
        word = rest;
    }
    best_start
}

#[inline]
const fn mask_range(start: u8, count: u8) -> u64 {
    debug_assert!(count >= 1 && count <= 64);
    (u64::MAX >> (64 - count)) << start
}

// === Slice carving & startup collapse ===

/// Points `slices` of the span at `gslice` back to its head and tags them with `ci_tag`.
#[inline]
unsafe fn tag_slices(
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    gslice: u32,
    slices: Range<u8>,
    ci_tag: u8,
) {
    let sc = slice_class_ptr(base_ptr);
    // SAFETY: Caller holds `SEG_LOCK` and owns the committed span.
    unsafe {
        for k in slices {
            let gs = (gslice + u32::from(k)) as usize;
            // Skip unchanged stores so read-mostly metadata lines stay shared across cores.
            if *maps.slice_off.add(gs) != k {
                *maps.slice_off.add(gs) = k;
            }
            if (*sc.add(gs)).load(Ordering::Relaxed) != ci_tag {
                (*sc.add(gs)).store(ci_tag, Ordering::Relaxed);
            }
        }
    }
}

unsafe fn carve_slices_locked(
    st: &mut SegState,
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    seg: *mut Segment,
    need: u8,
    ci_tag: u8,
    eff_home: usize,
) -> (SlabPtr, bool) {
    // SAFETY: Caller holds `SEG_LOCK` and verified `seg` has a free run of `need` slices.
    unsafe {
        let free = (*seg).free_mask;
        let is_med4k = (*seg).kind == SegKind::Med4K;
        // `Med4K` serves zeroed requests: prefer a run that needs no `memset`.
        let mut start = NO_FIT;
        if is_med4k {
            start = find_best_fit_slices(free & (*seg).virgin_mask, need);
        }
        if start == NO_FIT {
            start = find_best_fit_slices(free, need);
        }
        let rbits = mask_range(start, need);
        let virgin = ((*seg).virgin_mask & rbits) == rbits;

        if free == u64::MAX {
            st.activate((*seg).kind);
        }
        seg_unlink(st, seg);
        (*seg).free_mask = free & !rbits;
        if !is_med4k && (*seg).free_mask.count_ones() >= 16 {
            (*seg).home_shard = eff_home as u8;
        }
        seg_link(st, seg, LinkOrder::Head);

        let gslice = ((*seg).seg_idx << 6) + u32::from(start);
        tag_slices(maps, base_ptr, gslice, 0..need, ci_tag);
        let slab = SlabPtr::new_unchecked(maps.all_slabs.add(gslice as usize));
        slab.set_slice_and_cnt(gslice, need);
        slab.set_virgin(virgin);
        (slab, virgin)
    }
}

#[cold]
unsafe fn collect_startup_collapse_locked(
    st: &mut SegState,
    maps: &ArenaMaps,
    col_idxs: &mut [u32; 6],
) -> usize {
    st.startup_collapsed = true;
    if !thp_2m_supported() {
        return 0;
    }
    let mut cnt = 0usize;
    // SAFETY: Caller holds `SEG_LOCK` and `idx < st.next_fresh_seg <= committed_segs`.
    unsafe {
        for idx in 1..st.next_fresh_seg.min(24) {
            let seg = maps.all_segs.add(idx as usize);
            if (*seg).free_mask == 0 && (*seg).kind == SegKind::Slab4K && cnt < col_idxs.len() {
                (*seg).kind = SegKind::SlabThp;
                st.active_4k_segs -= 1;
                st.active_thp_segs += 1;
                col_idxs[cnt] = idx;
                cnt += 1;
            }
        }
    }
    cnt
}

#[inline]
fn seg_addr(base_ptr: *mut u8, seg_idx: u32) -> *mut c_void {
    base_ptr.wrapping_add((seg_idx as usize) << SEG_SHIFT).cast::<c_void>()
}

#[cold]
unsafe fn collapse_segs_outside_lock(base_ptr: *mut u8, idxs: &[u32]) {
    let _guard = ErrnoGuard::new();
    crate::stats::stat!(on_startup_collapse, idxs.len());
    for &sidx in idxs {
        let addr = seg_addr(base_ptr, sidx);
        // SAFETY: `addr` is a permanently committed 2 MiB-aligned arena segment. It may be freed or
        // purged concurrently; both `madvise` calls preserve its contents.
        unsafe {
            libc::madvise(addr, SEG_SIZE, libc::MADV_HUGEPAGE);
            crate::stats::stat!(on_madv_hugepage, SEG_SIZE);
            #[cfg_attr(
                not(feature = "stats"),
                expect(unused_variables, reason = "return code is only inspected by stats")
            )]
            let rc = libc::madvise(addr, SEG_SIZE, MADV_COLLAPSE);
            crate::stats::stat!(on_madv_collapse, rc == 0);
        }
    }
}

// === Private segment state, exact `FillBins`, selection, and purging ===

#[derive(Clone, Copy, PartialEq, Eq)]
enum LinkOrder {
    Head,
    Tail,
}

#[derive(Clone, Copy)]
struct CarveReq {
    need: u8,
    ci_tag: u8,
    home: usize,
}

struct CarvedOutcome {
    carved: (SlabPtr, bool),
    need_drain: bool,
    col_cnt: usize,
    col_idxs: [u32; 6],
}

unsafe fn finalize_carve_locked(
    st: &mut SegState,
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    seg: *mut Segment,
    req: CarveReq,
    cur_seg_idx: &mut Option<&mut u32>,
) -> CarvedOutcome {
    let mut col_idxs = [0u32; 6];
    let mut col_cnt = 0usize;
    // SAFETY: Caller holds `SEG_LOCK` and verified `seg` has a free run of `req.need` slices.
    let carved =
        unsafe { carve_slices_locked(st, maps, base_ptr, seg, req.need, req.ci_tag, req.home) };
    if let Some(cidx) = cur_seg_idx.as_deref_mut() {
        // SAFETY: `seg` is a live segment descriptor under `SEG_LOCK`.
        unsafe {
            *cidx = if (*seg).bin == BIN_NONE { u32::MAX } else { (*seg).seg_idx };
        }
    }
    if !st.startup_collapsed && st.peak_slab_segs >= STARTUP_COLLAPSE_SEGS {
        // SAFETY: Caller holds `SEG_LOCK`.
        col_cnt = unsafe { collect_startup_collapse_locked(st, maps, &mut col_idxs) };
    }
    let (budget, advanced) = st.advance_peak();
    let need_drain = st.needs_drain(budget);
    // Record the exact heap state under this lock whenever `peak_rss_units` advances (even if a
    // subsequent drain will run) so concurrent frees cannot corrupt the HWM breakdown.
    if advanced || !need_drain {
        record_seg_stats(st, advanced);
    }
    CarvedOutcome { carved, need_drain, col_cnt, col_idxs }
}

enum Select {
    Found(*mut Segment),
    /// At least one segment sits in `dirty_empty_4k`; purge one under `PURGE_LOCK`, then retry
    /// (or carve directly under `PURGE_LOCK + SEG_LOCK` if `MADV_DONTNEED` fails).
    NeedPurge4K {
        kind: SegKind,
        home: usize,
    },
    Oom,
}

/// Partially free segments of one shard, binned by longest free run (`1..=63`).
struct FillBins {
    nonempty: u64,
    head: [*mut Segment; 64],
    tail: [*mut Segment; 64],
}

impl FillBins {
    const EMPTY: Self =
        Self { nonempty: 0, head: [ptr::null_mut(); 64], tail: [ptr::null_mut(); 64] };

    /// Non-empty bins whose segments have a free run of at least `need` slices.
    #[inline]
    const fn fitting(&self, need: u8) -> u64 {
        self.nonempty & u64::MAX.unbounded_shl(need as u32)
    }

    /// Returns a segment with the shortest sufficient longest run, or null.
    #[inline]
    fn best(&self, need: u8) -> *mut Segment {
        let run = self.fitting(need).trailing_zeros() as usize;
        self.head.get(run).copied().unwrap_or(ptr::null_mut())
    }

    /// Returns a segment with the longest run of at least `need` slices, or null.
    #[inline]
    fn largest(&self, need: u8) -> *mut Segment {
        let run = 63usize.wrapping_sub(self.fitting(need).leading_zeros() as usize);
        self.head.get(run).copied().unwrap_or(ptr::null_mut())
    }
}

/// Singly linked stack of fully free segments.
struct SegStack {
    head: *mut Segment,
    len: u32,
}

impl SegStack {
    const EMPTY: Self = Self { head: ptr::null_mut(), len: 0 };

    unsafe fn push(&mut self, seg: *mut Segment) {
        // SAFETY: Caller holds `SEG_LOCK` and `seg` is in no list.
        unsafe { (*seg).seg_next = self.head };
        self.head = seg;
        self.len += 1;
    }

    /// Pops the most recently pushed segment, or returns null.
    unsafe fn pop(&mut self) -> *mut Segment {
        let seg = self.head;
        if !seg.is_null() {
            // SAFETY: Caller holds `SEG_LOCK`.
            unsafe { self.head = (*seg).seg_next };
            self.len -= 1;
        }
        seg
    }
}

struct SegState {
    bins: [FillBins; EFF_SHARDS],
    empty_thp: SegStack,
    dirty_empty_4k: SegStack,
    purged_thp: SegStack,
    purged_4k: SegStack,
    next_fresh_seg: u32,
    active_slab_segs: u32,
    peak_slab_segs: u32,
    active_thp_segs: u32,
    active_4k_segs: u32,
    peak_rss_units: u32,
    startup_collapsed: bool,
    watermarks: CommitWatermarks,
}

impl SegState {
    /// Raises `peak_rss_units` to the live 2:1 weighted size and returns `(budget, advanced_hwm)`.
    fn advance_peak(&mut self) -> (u32, bool) {
        let live = (LARGE_THP_SEGS.load(Ordering::Relaxed) as u32)
            .saturating_add(self.active_thp_segs)
            .saturating_mul(2)
            .saturating_add(self.active_4k_segs);
        let advanced = live > self.peak_rss_units;
        if advanced {
            self.peak_rss_units = live;
        }
        (self.peak_rss_units - live, advanced)
    }

    #[inline]
    const fn empty_thp_cap(&self) -> u32 {
        if self.peak_slab_segs < EMPTY_THP_LARGE_MIN_SEGS {
            EMPTY_THP_CAP_SMALL
        } else {
            EMPTY_THP_CAP_LARGE
        }
    }

    #[inline]
    const fn needs_drain(&self, budget: u32) -> bool {
        let over = self.empty_thp.len * 2 + self.dirty_empty_4k.len > budget;
        self.dirty_empty_4k.len > if over { 0 } else { DIRTY_EMPTY_4K_CAP }
            || self.empty_thp.len > if over { 0 } else { self.empty_thp_cap() }
    }

    /// Accounts for a fully free segment that receives its first slab.
    fn activate(&mut self, kind: SegKind) {
        if kind == SegKind::SlabThp {
            self.active_thp_segs += 1;
        } else {
            self.active_4k_segs += 1;
        }
        if kind != SegKind::Med4K {
            self.active_slab_segs += 1;
            if self.active_slab_segs > self.peak_slab_segs {
                self.peak_slab_segs = self.active_slab_segs;
                PEAK_SLAB_SEGS_PUB.store(self.peak_slab_segs, Ordering::Relaxed);
            }
        }
    }

    /// Reverses [`Self::activate`] when the last slab of a segment is freed.
    fn deactivate(&mut self, kind: SegKind) {
        if kind == SegKind::SlabThp {
            self.active_thp_segs -= 1;
        } else {
            self.active_4k_segs -= 1;
        }
        if kind != SegKind::Med4K {
            self.active_slab_segs -= 1;
        }
    }

    /// Returns the best-fitting segment across `shards`, or null.
    fn best_in(&self, shards: Range<usize>, need: u8) -> *mut Segment {
        shards
            .min_by_key(|&sh| self.bins[sh].fitting(need).trailing_zeros())
            .map_or(ptr::null_mut(), |sh| self.bins[sh].best(need))
    }
}

// SAFETY: Accessed exclusively while holding `SEG_LOCK`.
unsafe impl Sync for SegState {}

static SEG_STATE: SyncUnsafeCell<SegState> = SyncUnsafeCell::new(SegState {
    bins: [const { FillBins::EMPTY }; EFF_SHARDS],
    empty_thp: SegStack::EMPTY,
    dirty_empty_4k: SegStack::EMPTY,
    purged_thp: SegStack::EMPTY,
    purged_4k: SegStack::EMPTY,
    next_fresh_seg: 0,
    active_slab_segs: 0,
    peak_slab_segs: 0,
    active_thp_segs: 0,
    active_4k_segs: 0,
    peak_rss_units: 0,
    startup_collapsed: false,
    watermarks: CommitWatermarks::ZERO,
});

unsafe fn seg_unlink(st: &mut SegState, seg: *mut Segment) {
    // SAFETY: Caller holds `SEG_LOCK`.
    unsafe {
        let run = usize::from((*seg).bin);
        if (*seg).bin == BIN_NONE {
            return;
        }
        let bins = &mut st.bins[usize::from((*seg).home_shard)];
        let (prev, next) = ((*seg).seg_prev, (*seg).seg_next);
        if prev.is_null() {
            bins.head[run] = next;
        } else {
            (*prev).seg_next = next;
        }
        if next.is_null() {
            bins.tail[run] = prev;
        } else {
            (*next).seg_prev = prev;
        }
        if bins.head[run].is_null() {
            bins.nonempty &= !(1u64 << run);
        }
        (*seg).bin = BIN_NONE;
    }
}

unsafe fn seg_link(st: &mut SegState, seg: *mut Segment, order: LinkOrder) {
    // SAFETY: Caller holds `SEG_LOCK` and `seg` is unlinked and not fully free.
    unsafe {
        let run = usize::from(compute_max_run((*seg).free_mask));
        if run == 0 {
            return;
        }
        (*seg).bin = run as u8;
        let bins = &mut st.bins[usize::from((*seg).home_shard)];
        let (prev, next) = match order {
            LinkOrder::Head => (ptr::null_mut(), bins.head[run]),
            LinkOrder::Tail => (bins.tail[run], ptr::null_mut()),
        };
        (*seg).seg_prev = prev;
        (*seg).seg_next = next;
        if prev.is_null() {
            bins.head[run] = seg;
        } else {
            (*prev).seg_next = seg;
        }
        if next.is_null() {
            bins.tail[run] = seg;
        } else {
            (*next).seg_prev = seg;
        }
        bins.nonempty |= 1u64 << run;
    }
}

/// Pops cached empty segments that exceed `budget` weighted units (`THP = 2`, `4K = 1`) or the
/// adaptive slack caps (`EMPTY_THP_CAP_SMALL`/`LARGE`, `DIRTY_EMPTY_4K_CAP`), 4K segments first.
///
/// Runs at allocation time, keeping Peak RSS bounded without issuing `MADV_DONTNEED` on `free`.
/// `held_thp`/`held_4k` count failed segments temporarily held aside in the current drain pass so
/// budget checks still account for their resident memory while allowing reclaimable segments behind
/// them to be reached. A full `out` means more segments may remain.
unsafe fn collect_cached_segs_locked(
    st: &mut SegState,
    budget: u32,
    held_thp: u32,
    held_4k: u32,
    out: &mut [*mut Segment; DRAIN_BATCH_CAP],
) -> usize {
    let thp_cap = st.empty_thp_cap();
    for (cnt, slot) in out.iter_mut().enumerate() {
        let total_thp = st.empty_thp.len + held_thp;
        let total_4k = st.dirty_empty_4k.len + held_4k;
        let over = total_thp * 2 + total_4k > budget;
        // SAFETY: Caller holds `SEG_LOCK`.
        *slot = unsafe {
            if st.dirty_empty_4k.len > 0 && total_4k > if over { 0 } else { DIRTY_EMPTY_4K_CAP } {
                st.dirty_empty_4k.pop()
            } else if st.empty_thp.len > 0 && total_thp > if over { 0 } else { thp_cap } {
                st.empty_thp.pop()
            } else {
                return cnt;
            }
        };
    }
    DRAIN_BATCH_CAP
}

/// Purges cached empty segments in batches until they fit `budget`, holding `PURGE_LOCK` across
/// pop -> `MADV_DONTNEED` -> reinsert so `fork()` can never orphan an in-flight batch.
/// Segments whose `MADV_DONTNEED` fails (e.g., locked pages) are held aside until this pass ends
/// so they neither spin nor hide reclaimable segments deeper in the stacks.
/// Returns `true` only if at least one `MADV_DONTNEED` succeeded.
#[cold]
fn drain_cached(budget: impl Fn(&mut SegState) -> (u32, bool)) -> bool {
    let mut purged_any = false;
    let mut failed_thp = SegStack::EMPTY;
    let mut failed_4k = SegStack::EMPTY;
    PURGE_LOCK.lock();
    loop {
        let mut batch = [ptr::null_mut::<Segment>(); DRAIN_BATCH_CAP];
        SEG_LOCK.lock();
        // SAFETY: Protected by `PURGE_LOCK` and `SEG_LOCK`.
        let cnt = unsafe {
            let st = &mut *SEG_STATE.get();
            let (units, advanced) = budget(st);
            let cnt =
                collect_cached_segs_locked(st, units, failed_thp.len, failed_4k.len, &mut batch);
            record_seg_stats(st, advanced);
            SEG_LOCK.unlock();
            cnt
        };
        if cnt == 0 {
            break;
        }
        // SAFETY: Holding `PURGE_LOCK`; every segment in `batch[..cnt]` was popped under `SEG_LOCK`.
        purged_any |=
            unsafe { purge_batch_under_purge_lock(&batch[..cnt], &mut failed_thp, &mut failed_4k) };
    }
    if failed_thp.len > 0 || failed_4k.len > 0 {
        SEG_LOCK.lock();
        // SAFETY: Protected by `PURGE_LOCK` and `SEG_LOCK`; reinsert failed segments before unlock.
        unsafe {
            let st = &mut *SEG_STATE.get();
            loop {
                let seg = failed_thp.pop();
                if seg.is_null() {
                    break;
                }
                st.empty_thp.push(seg);
            }
            loop {
                let seg = failed_4k.pop();
                if seg.is_null() {
                    break;
                }
                st.dirty_empty_4k.push(seg);
            }
            record_seg_stats(st, false);
            SEG_LOCK.unlock();
        }
    }
    // SAFETY: Acquired `PURGE_LOCK` above.
    unsafe {
        PURGE_LOCK.unlock();
    }
    purged_any
}

#[cold]
unsafe fn purge_batch_under_purge_lock(
    segs: &[*mut Segment],
    failed_thp: &mut SegStack,
    failed_4k: &mut SegStack,
) -> bool {
    let _guard = ErrnoGuard::new();
    crate::stats::stat!(on_seg_drain, segs.len());
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    let mut ok = [false; DRAIN_BATCH_CAP];
    let mut any_ok = false;

    for (idx, &seg) in segs.iter().enumerate() {
        // SAFETY: `seg` holds no live slab and is exclusively owned under `PURGE_LOCK`.
        unsafe {
            let addr = seg_addr(base_ptr, (*seg).seg_idx);
            let purged = libc::madvise(addr, SEG_SIZE, libc::MADV_DONTNEED) == 0;
            (*seg).virgin_mask = if purged { u64::MAX } else { 0 };
            ok[idx] = purged;
            any_ok |= purged;
        }
        crate::stats::stat!(on_madv_dontneed, SEG_SIZE);
    }

    if any_ok {
        SEG_LOCK.lock();
        // SAFETY: Protected by `PURGE_LOCK` and `SEG_LOCK`.
        unsafe {
            let st = &mut *SEG_STATE.get();
            for (idx, &seg) in segs.iter().enumerate() {
                if ok[idx] {
                    if (*seg).kind == SegKind::SlabThp {
                        st.purged_thp.push(seg);
                    } else {
                        st.purged_4k.push(seg);
                    }
                }
            }
            SEG_LOCK.unlock();
        }
    }
    for (idx, &seg) in segs.iter().enumerate() {
        if !ok[idx] {
            // SAFETY: `seg` is exclusively owned under `PURGE_LOCK` and not in any list.
            unsafe {
                if (*seg).kind == SegKind::SlabThp {
                    failed_thp.push(seg);
                } else {
                    failed_4k.push(seg);
                }
            }
        }
    }
    any_ok
}

#[cold]
fn purge_one_dirty_4k_or_carve(
    base_ptr: *mut u8,
    req: CarveReq,
    cur_seg_idx: &mut Option<&mut u32>,
    kind: SegKind,
) -> Option<CarvedOutcome> {
    let _guard = ErrnoGuard::new();
    let mut outcome = None;
    PURGE_LOCK.lock();
    SEG_LOCK.lock();
    // SAFETY: Protected by `PURGE_LOCK` and `SEG_LOCK`.
    let seg = unsafe {
        let seg = (*SEG_STATE.get()).dirty_empty_4k.pop();
        SEG_LOCK.unlock();
        seg
    };
    if !seg.is_null() {
        // SAFETY: `seg` holds no live slab and is exclusively owned under `PURGE_LOCK`.
        let purged = unsafe {
            let addr = seg_addr(base_ptr, (*seg).seg_idx);
            let purged = libc::madvise(addr, SEG_SIZE, libc::MADV_DONTNEED) == 0;
            (*seg).virgin_mask = if purged { u64::MAX } else { 0 };
            purged
        };
        crate::stats::stat!(on_seg_drain, 1);
        crate::stats::stat!(on_madv_dontneed, SEG_SIZE);
        SEG_LOCK.lock();
        // SAFETY: Protected by `PURGE_LOCK` and `SEG_LOCK`.
        unsafe {
            let st = &mut *SEG_STATE.get();
            if purged {
                st.purged_4k.push(seg);
            } else {
                // `MADV_DONTNEED` failed (e.g., `mlockall`): carve directly from this empty
                // segment while holding `PURGE_LOCK + SEG_LOCK` so it immediately becomes an
                // active 4K segment (`virgin_mask == 0`), never misclassified into `purged_4k`.
                (*seg).kind = kind;
                (*seg).home_shard = req.home as u8;
                outcome =
                    Some(finalize_carve_locked(st, arena_maps(), base_ptr, seg, req, cur_seg_idx));
            }
            SEG_LOCK.unlock();
        }
    }
    // SAFETY: Acquired `PURGE_LOCK` above.
    unsafe {
        PURGE_LOCK.unlock();
    }
    outcome
}

unsafe fn seg_commit_fresh_locked(st: &mut SegState, maps: &ArenaMaps) -> *mut Segment {
    let sidx = st.next_fresh_seg;
    if !commit_segments_locked(&mut st.watermarks, sidx + 1) {
        return ptr::null_mut();
    }
    st.next_fresh_seg = sidx + 1;
    // SAFETY: `commit_segments_locked` committed zero-filled `all_segs[sidx]` under `SEG_LOCK`.
    unsafe {
        let seg = maps.all_segs.add(sidx as usize);
        (*seg).seg_idx = sidx;
        (*seg).free_mask = u64::MAX;
        (*seg).virgin_mask = u64::MAX;
        seg
    }
}

/// Takes a fully free segment of `kind` for `home`:
/// - `SlabThp`: `empty_thp`, then `purged_thp`, then fresh commit + `MADV_HUGEPAGE`.
/// - `Slab4K` / `Med4K`: `purged_4k`, then `NeedPurge4K` if `dirty_empty_4k` is non-empty, then fresh commit.
unsafe fn seg_take_empty_locked(
    st: &mut SegState,
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    kind: SegKind,
    home: usize,
) -> Select {
    // SAFETY: Caller holds `SEG_LOCK`.
    unsafe {
        let mut seg;
        if kind == SegKind::SlabThp {
            seg = st.empty_thp.pop();
            if seg.is_null() {
                seg = st.purged_thp.pop();
                if !seg.is_null() {
                    crate::stats::stat!(on_seg_reuse, crate::stats::SegReuseKind::PurgedThp);
                }
            } else {
                crate::stats::stat!(on_seg_reuse, crate::stats::SegReuseKind::EmptyThp);
            }
        } else {
            seg = st.purged_4k.pop();
            if seg.is_null() {
                if st.dirty_empty_4k.len > 0 {
                    crate::stats::stat!(on_seg_reuse, crate::stats::SegReuseKind::LazyPurge4K);
                    return Select::NeedPurge4K { kind, home };
                }
            } else {
                crate::stats::stat!(on_seg_reuse, crate::stats::SegReuseKind::Purged4K);
            }
        }
        if seg.is_null() {
            seg = seg_commit_fresh_locked(st, maps);
            if seg.is_null() {
                return Select::Oom;
            }
            crate::stats::stat!(
                on_seg_fresh,
                match kind {
                    SegKind::Med4K => crate::stats::SegFreshKind::Med4K,
                    SegKind::Slab4K => crate::stats::SegFreshKind::Slab4K,
                    SegKind::SlabThp => crate::stats::SegFreshKind::SlabThp,
                },
            );
            if kind == SegKind::SlabThp && thp_2m_supported() {
                let _guard = ErrnoGuard::new();
                libc::madvise(seg_addr(base_ptr, (*seg).seg_idx), SEG_SIZE, libc::MADV_HUGEPAGE);
                crate::stats::stat!(on_madv_hugepage, SEG_SIZE);
            }
        }
        (*seg).kind = kind;
        (*seg).home_shard = home as u8;
        Select::Found(seg)
    }
}

#[inline]
#[cfg_attr(
    not(feature = "stats"),
    expect(
        unused_variables,
        reason = "the stat! macro expands to nothing when the stats feature is disabled"
    )
)]
fn record_seg_stats(st: &SegState, advanced_hwm: bool) {
    crate::stats::stat!(
        record_seg_snapshot,
        crate::stats::SegSnapshot {
            active_thp: st.active_thp_segs,
            active_4k: st.active_4k_segs,
            active_slab: st.active_slab_segs,
            empty_thp: st.empty_thp.len,
            dirty_4k: st.dirty_empty_4k.len,
            large_thp: LARGE_THP_SEGS.load(Ordering::Relaxed) as u32,
            committed: st.watermarks.committed_segs,
            peak_rss_units: st.peak_rss_units,
            peak_slab: st.peak_slab_segs,
            advanced_hwm,
        },
    );
}

unsafe fn select_med4k_segment_locked(
    st: &mut SegState,
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    need: u8,
) -> Select {
    // SAFETY: Caller holds `SEG_LOCK`.
    unsafe {
        let bins = &st.bins[MED4K_SHARD];
        let mut avail = bins.fitting(need);
        while avail != 0 {
            let mut cand = bins.head[avail.trailing_zeros() as usize];
            avail &= avail - 1;
            while !cand.is_null() {
                if compute_max_run((*cand).free_mask & (*cand).virgin_mask) >= need {
                    return Select::Found(cand);
                }
                cand = (*cand).seg_next;
            }
        }
        let dirty = bins.best(need);
        if !dirty.is_null() {
            return Select::Found(dirty);
        }
        match seg_take_empty_locked(st, maps, base_ptr, SegKind::Med4K, MED4K_SHARD) {
            Select::Oom => seg_take_empty_locked(st, maps, base_ptr, SegKind::SlabThp, 1),
            taken @ (Select::Found(_) | Select::NeedPurge4K { .. }) => taken,
        }
    }
}

unsafe fn select_slab_segment_locked(
    st: &mut SegState,
    maps: &ArenaMaps,
    base_ptr: *mut u8,
    need: u8,
    cur_seg_hint: Option<u32>,
    eff_home: usize,
) -> Select {
    // SAFETY: Caller holds `SEG_LOCK`.
    unsafe {
        if let Some(cidx) = cur_seg_hint
            && cidx < st.next_fresh_seg
        {
            let cur = maps.all_segs.add(cidx as usize);
            if (*cur).bin >= need && usize::from((*cur).home_shard) == eff_home {
                return Select::Found(cur);
            }
        }

        let mut seg = st.bins[eff_home].best(need);
        if seg.is_null() && eff_home >= 2 {
            seg = st.best_in(2..EFF_SHARDS, need);
            if seg.is_null() {
                seg = st.bins[1].largest(need.max(4));
            }
        }
        if !seg.is_null() {
            return Select::Found(seg);
        }

        // Promote slab segments to 2 MiB THP once `peak_slab_segs >= SLAB_THP_STARTUP_SEGS` (6),
        // or earlier once `peak_slab_segs >= SLAB_THP_DENSE_MIN_SEGS` (3) when total committed
        // segments have not outrun slab peaks (`next_fresh_seg <= peak_slab_segs + 1`).
        let use_thp = st.peak_slab_segs >= SLAB_THP_STARTUP_SEGS
            || (st.peak_slab_segs >= SLAB_THP_DENSE_MIN_SEGS
                && st.next_fresh_seg <= st.peak_slab_segs + 1);
        let kind = if use_thp { SegKind::SlabThp } else { SegKind::Slab4K };
        match seg_take_empty_locked(st, maps, base_ptr, kind, eff_home) {
            Select::Oom => {}
            taken @ (Select::Found(_) | Select::NeedPurge4K { .. }) => return taken,
        }

        // The arena is exhausted: take any slab segment that still fits, then an empty segment of
        // the other kind.
        let seg = st.best_in(1..EFF_SHARDS, need);
        if !seg.is_null() {
            return Select::Found(seg);
        }
        let other = if use_thp { SegKind::Slab4K } else { SegKind::SlabThp };
        seg_take_empty_locked(st, maps, base_ptr, other, eff_home)
    }
}
