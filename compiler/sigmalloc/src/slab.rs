//! Lock-free out-of-band bitmap slabs, [`SlabPtr`] raw-field handle (zero `&Slab`/`&mut Slab`
//! aliasing), sharded detached-partial pools, and SIMD batched slab return.

use core::cell::UnsafeCell;
use core::hint::assert_unchecked;
use core::mem::MaybeUninit;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::classes::{
    BITMAP_WORDS_PER_SLICE, CLASS_FULL_RETAIN, CLASS_INV_MUL, CLASS_MEDIUM, CLASS_SIZES,
    CLASS_SLAB_SLICES, LocalState, MAX_SLAB_BITMAP_WORDS, NUM_CLASSES, SEG_SIZE, SHARDS,
    SLAB_FLAG_VIRGIN, SLICE_SHIFT, SLICE_SIZE, SlabState, StateUsed, TCACHE_CLASSES,
    WARM_ACTIVE_MAX_SIZE, ZEROED_TIER_SUCCESSORS_MIN, ZEROED_TIER_THP_MIN_BYTES, ZEROED_TIER_UNIT,
};
use crate::large::alloc_large;
use crate::os::{ARENA_BOUNDS, FutexMutex, arena_maps, ensure_arena_init};
use crate::segment::{SliceOrigin, max_zeroed_slab_bytes, seg_alloc_slices_aff, seg_free_slices};
use crate::simd::{AlignedHeads, HeadVec, prefetch_slab_write};
use crate::tbin::{Heap, TLS_HEAP, ensure_thread_init, thread_home_shard, thread_owner_id};

// === Exact 64-byte (1 cache line) out-of-band slab descriptor & raw-pointer handle ===

#[repr(C, align(64))]
pub(crate) struct Slab {
    pub state_used: AtomicU64,
    pub owner: AtomicUsize,
    pub next: Option<SlabPtr>,
    pub prev: Option<SlabPtr>,
    pub block_size: u32,
    pub slice_and_cnt: u32,
    pub bump_idx: u16,
    pub capacity: u16,
    pub class_idx: u8,
    pub local_flags: u8,
    pub nwords: u8,
    pub pool_shard: u8,
    pub inline_bits: [AtomicU64; 2],
}

const _: () = assert!(size_of::<Slab>() == 64);

/// A non-null raw handle to an out-of-band [`Slab`] descriptor.
///
/// Remote frees concurrently execute atomic RMWs on `state_used` and `inline_bits` (and relaxed
/// loads of `owner`) while the owning thread mutates `next`, `prev`, `bump_idx`, and `local_flags`.
/// Every method projects a single field via `&raw const` / `&raw mut` so live descriptors never
/// form `&Slab` or `&mut Slab`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlabPtr(NonNull<Slab>);

impl SlabPtr {
    #[inline]
    pub(crate) unsafe fn new_unchecked(ptr: *mut Slab) -> Self {
        // SAFETY: Caller guarantees `ptr` is non-null and points to a committed `Slab` descriptor.
        Self(unsafe { NonNull::new_unchecked(ptr) })
    }

    #[inline]
    fn as_ptr(self) -> *mut Slab {
        self.0.as_ptr()
    }

    #[inline]
    pub(crate) unsafe fn state_used<'a>(self) -> &'a AtomicU64 {
        // SAFETY: Raw single-field projection avoids forming `&Slab` across owner-mutable fields.
        unsafe {
            let ptr = &raw const (*self.as_ptr()).state_used;
            &*ptr
        }
    }

    #[inline]
    pub(crate) unsafe fn owner<'a>(self) -> &'a AtomicUsize {
        // SAFETY: Raw single-field projection avoids forming `&Slab` across owner-mutable fields.
        unsafe {
            let ptr = &raw const (*self.as_ptr()).owner;
            &*ptr
        }
    }

    #[inline]
    pub(crate) unsafe fn next(self) -> Option<Self> {
        // SAFETY: Caller owns the list containing `self`.
        unsafe { (&raw const (*self.as_ptr()).next).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_next(self, next: Option<Self>) {
        // SAFETY: Caller owns the list containing `self`.
        unsafe { (&raw mut (*self.as_ptr()).next).write(next) }
    }

    #[inline]
    pub(crate) unsafe fn prev(self) -> Option<Self> {
        // SAFETY: Caller owns the list containing `self`.
        unsafe { (&raw const (*self.as_ptr()).prev).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_prev(self, prev: Option<Self>) {
        // SAFETY: Caller owns the list containing `self`.
        unsafe { (&raw mut (*self.as_ptr()).prev).write(prev) }
    }

    #[inline]
    pub(crate) unsafe fn block_size(self) -> u32 {
        // SAFETY: Immutable for slab classes; for medium spans the caller exclusively owns the allocation.
        unsafe { (&raw const (*self.as_ptr()).block_size).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_block_size(self, bs: u32) {
        // SAFETY: Caller holds exclusive initialization or `SEG_LOCK` ownership.
        unsafe { (&raw mut (*self.as_ptr()).block_size).write(bs) }
    }

    #[inline]
    pub(crate) unsafe fn global_slice(self) -> u32 {
        // SAFETY: Immutable for slab classes; for medium spans the caller exclusively owns the allocation.
        unsafe { (&raw const (*self.as_ptr()).slice_and_cnt).read() & 0x00FF_FFFF }
    }

    #[inline]
    pub(crate) unsafe fn num_slices(self) -> u8 {
        // SAFETY: Immutable for slab classes; for medium spans the caller exclusively owns the allocation.
        unsafe { ((&raw const (*self.as_ptr()).slice_and_cnt).read() >> 24) as u8 }
    }

    #[inline]
    pub(crate) unsafe fn set_slice_and_cnt(self, gslice: u32, count: u8) {
        // SAFETY: Caller holds `SEG_LOCK` during slice carving or medium growth.
        unsafe {
            (&raw mut (*self.as_ptr()).slice_and_cnt).write(gslice | (u32::from(count) << 24));
        }
    }

    #[inline]
    pub(crate) unsafe fn bump_idx(self) -> u16 {
        // SAFETY: Calling thread owns `self`.
        unsafe { (&raw const (*self.as_ptr()).bump_idx).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_bump_idx(self, idx: u16) {
        // SAFETY: Calling thread owns `self`.
        unsafe { (&raw mut (*self.as_ptr()).bump_idx).write(idx) }
    }

    #[inline]
    pub(crate) unsafe fn capacity(self) -> u16 {
        // SAFETY: `capacity` is immutable while live.
        unsafe { (&raw const (*self.as_ptr()).capacity).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_capacity(self, cap: u16) {
        // SAFETY: Caller is initializing `self`.
        unsafe { (&raw mut (*self.as_ptr()).capacity).write(cap) }
    }

    #[inline]
    pub(crate) unsafe fn class_idx(self) -> u8 {
        // SAFETY: `class_idx` is immutable while live.
        unsafe { (&raw const (*self.as_ptr()).class_idx).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_class_idx(self, ci: u8) {
        // SAFETY: Caller is initializing `self`.
        unsafe { (&raw mut (*self.as_ptr()).class_idx).write(ci) }
    }

    #[inline]
    pub(crate) unsafe fn local_state(self) -> LocalState {
        // SAFETY: Calling thread owns `self`.
        unsafe { LocalState::from_flags((&raw const (*self.as_ptr()).local_flags).read()) }
    }

    #[inline]
    pub(crate) unsafe fn set_local_state(self, state: LocalState) {
        // SAFETY: Calling thread owns `self`.
        unsafe {
            let fp = &raw mut (*self.as_ptr()).local_flags;
            fp.write((fp.read() & SLAB_FLAG_VIRGIN) | state.bits());
        }
    }

    #[inline]
    pub(crate) unsafe fn is_virgin(self) -> bool {
        // SAFETY: Calling thread owns `self`.
        unsafe { ((&raw const (*self.as_ptr()).local_flags).read() & SLAB_FLAG_VIRGIN) != 0 }
    }

    #[inline]
    pub(crate) unsafe fn set_virgin(self, virgin: bool) {
        // SAFETY: Calling thread owns `self` or holds `SEG_LOCK` at carve time.
        unsafe {
            let fp = &raw mut (*self.as_ptr()).local_flags;
            let cur = fp.read();
            fp.write(if virgin { cur | SLAB_FLAG_VIRGIN } else { cur & !SLAB_FLAG_VIRGIN });
        }
    }

    #[inline]
    pub(crate) unsafe fn nwords(self) -> u8 {
        // SAFETY: `nwords` is immutable while live.
        unsafe { (&raw const (*self.as_ptr()).nwords).read() }
    }

    #[inline]
    pub(crate) unsafe fn set_nwords(self, nw: u8) {
        // SAFETY: Caller is initializing `self`.
        unsafe { (&raw mut (*self.as_ptr()).nwords).write(nw) }
    }

    #[inline]
    pub(crate) unsafe fn set_pool_shard(self, sh: u8) {
        // SAFETY: Caller is initializing `self`; immutable thereafter so push/remove always hit the same shard.
        unsafe { (&raw mut (*self.as_ptr()).pool_shard).write(sh) }
    }

    #[inline]
    pub(crate) unsafe fn pool_shard(self) -> usize {
        // SAFETY: `pool_shard` (< SHARDS) is written once at slab creation and immutable while live.
        unsafe { usize::from((&raw const (*self.as_ptr()).pool_shard).read()) }
    }

    #[inline]
    pub(crate) unsafe fn inline_bits(self) -> *mut AtomicU64 {
        // SAFETY: Raw field projection into `inline_bits`.
        unsafe { (&raw mut (*self.as_ptr()).inline_bits).cast::<AtomicU64>() }
    }

    #[inline]
    pub(crate) unsafe fn bitmap_for(self, gslice: u32) -> *mut AtomicU64 {
        // SAFETY: `self` is a valid slab descriptor in committed arena maps.
        unsafe {
            if self.nwords() <= 2 {
                self.inline_bits()
            } else {
                arena_maps().all_bitmaps.add((gslice as usize) * BITMAP_WORDS_PER_SLICE)
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn clear_bitmap(self) {
        #[cold]
        #[inline(never)]
        unsafe fn clear_ext_bitmap(gslice: u32, nw: usize) {
            // SAFETY: Caller exclusively owns the committed slab descriptor for `gslice`.
            unsafe {
                let bits = arena_maps().all_bitmaps.add((gslice as usize) * BITMAP_WORDS_PER_SLICE);
                let mut word = 0;
                while word < nw {
                    (*bits.add(word)).store(0, Ordering::Relaxed);
                    word += 1;
                }
            }
        }

        // SAFETY: Caller owns or is initializing `self`.
        unsafe {
            let nw = usize::from(self.nwords());
            if nw <= 2 {
                let ib = self.inline_bits();
                (*ib).store(0, Ordering::Relaxed);
                if nw == 2 {
                    (*ib.add(1)).store(0, Ordering::Relaxed);
                }
                return;
            }
            clear_ext_bitmap(self.global_slice(), nw);
        }
    }

    #[inline]
    pub(crate) unsafe fn reset_empty_reuse(self) {
        // SAFETY: Caller exclusively owns `self` with `used == 0`.
        unsafe {
            self.clear_bitmap();
            self.set_bump_idx(0);
            self.set_virgin(false);
        }
    }

    #[inline]
    pub(crate) unsafe fn base_ptr(self, arena_base: *mut u8) -> *mut u8 {
        // SAFETY: Caller guarantees `self` is a valid slab descriptor; `wrapping_add` preserves provenance.
        let gs = unsafe { self.global_slice() as usize };
        arena_base.wrapping_add(gs << SLICE_SHIFT)
    }
}

// === Sharded detached-partial slab pools ===

#[repr(C, align(64))]
pub(crate) struct ClassPool {
    pub lock: FutexMutex,
    pub head: UnsafeCell<Option<SlabPtr>>,
    pub count: AtomicU32,
}

// SAFETY: `head` is mutated exclusively while holding `lock`.
unsafe impl Sync for ClassPool {}

impl ClassPool {
    const fn new() -> Self {
        Self { lock: FutexMutex::new(), head: UnsafeCell::new(None), count: AtomicU32::new(0) }
    }
}

const _: () = assert!(size_of::<ClassPool>() == 64);

pub(crate) static SHARD_POOLS: [[ClassPool; NUM_CLASSES]; SHARDS] =
    [const { [const { ClassPool::new() }; NUM_CLASSES] }; SHARDS];

/// Per-class bitmask of shards (`0..SHARDS`) whose `SHARD_POOLS[sh][ci].count > 0`.
static CLASS_PARTIAL_SHARDS: [AtomicU32; NUM_CLASSES] = [const { AtomicU32::new(0) }; NUM_CLASSES];

/// Maximum `used` count below which a full or detached slab re-enters partial reuse.
///
/// Requires `min(cap / 8, 32)` free slots (`4..=32`) on `<= 1024 B` (`cap >= 32`) slabs so
/// `tbin_refill` pulls multi-slot runs (up to a full batch for `<= 128 B`) from one slab instead
/// of thrashing on single-slot openings across foreign segments.
#[inline]
const fn detach_partial_thresh(cap: u32) -> u32 {
    if cap < 32 {
        cap
    } else {
        let min_free = if (cap >> 3) < 32 { cap >> 3 } else { 32 };
        cap - (min_free - 1)
    }
}

// === Primary allocation & deallocation entry points ===

#[cold]
#[inline(never)]
pub(crate) fn alloc_slab_direct(ci: usize, out_zeroed: Option<&mut bool>) -> *mut u8 {
    if !ensure_thread_init() {
        return alloc_unowned_fallback(ci, out_zeroed);
    }
    // SAFETY: `ensure_thread_init()` succeeded.
    unsafe {
        let heap = TLS_HEAP.get();
        crate::stats::stat!(on_slab_direct_alloc);
        let Some(slab) = acquire_active_slab(heap, ci) else {
            return alloc_large(CLASS_SIZES[ci] as usize, 16, out_zeroed);
        };
        slab_take_one_owned(slab, out_zeroed)
    }
}

#[inline]
unsafe fn try_alloc_from_pool(sh: usize, ci: usize, out_zeroed: Option<&mut bool>) -> *mut u8 {
    let pool = &SHARD_POOLS[sh][ci];
    if pool.count.load(Ordering::Relaxed) == 0 {
        return ptr::null_mut();
    }
    pool.lock.lock();
    // SAFETY: Protected by `pool.lock`.
    unsafe {
        let Some(slab) = pool_adopt_locked(pool, sh, ci, 0) else {
            pool.lock.unlock();
            return ptr::null_mut();
        };
        let ptr = slab_take_one_owned(slab, out_zeroed);
        let cap = u32::from(slab.capacity());
        let gslice = slab.global_slice();
        let nslices = slab.num_slices();
        let retire = publish_detached_locked(pool, sh, ci, slab, cap);
        pool.lock.unlock();
        if retire {
            seg_free_slices(gslice, nslices);
        }
        ptr
    }
}

fn carve_shared_detached_slab(
    ci: usize,
    home: usize,
    pool_sh: usize,
    out_zeroed: Option<&mut bool>,
) -> *mut u8 {
    let Some((slab, virgin)) = seg_alloc_slices_aff(
        CLASS_SLAB_SLICES[ci],
        u8::try_from(ci).unwrap_or(0),
        None,
        home,
        SliceOrigin::Ordinary,
    ) else {
        return alloc_large(CLASS_SIZES[ci] as usize, 16, out_zeroed);
    };
    // SAFETY: `slab` was freshly carved; every slab class has `cap >= 2` (`1 < detach_partial_thresh(cap)`),
    // and `pool_shard = pool_sh` routes subsequent remote frees to `SHARD_POOLS[pool_sh][ci]`.
    unsafe {
        init_fresh_slab(
            slab,
            ci,
            0,
            pool_sh as u8,
            SlabState::DetachedPartial,
            1,
            LocalState::None,
        );
        let pool = &SHARD_POOLS[pool_sh][ci];
        pool.lock.lock();
        pool_push_locked(pool, pool_sh, ci, slab);
        pool.lock.unlock();
        if let Some(flag) = out_zeroed {
            *flag = virgin;
        }
        slab.base_ptr(ARENA_BOUNDS.base.load(Ordering::Relaxed))
    }
}

const ZEROED_TIERS: usize = SEG_SIZE / ZEROED_TIER_UNIT + 1;
static ZEROED_TIER_SEEN: [AtomicU8; ZEROED_TIERS] = [const { AtomicU8::new(0) }; ZEROED_TIERS];

/// Reports whether a zeroed medium tier of `size` bytes is expected to be dense.
///
/// `rustc`'s `VecCache` allocates one zeroed bucket per tier and doubles the tier size, so repeated
/// requests for `2 * size` indicate that caches already index past the entire `size` tier.
fn is_dense_zeroed_tier(size: usize) -> bool {
    if !size.is_multiple_of(ZEROED_TIER_UNIT) {
        return false;
    }
    let tier = size / ZEROED_TIER_UNIT;
    let seen = ZEROED_TIER_SEEN[tier].load(Ordering::Relaxed);
    ZEROED_TIER_SEEN[tier].store(seen.saturating_add(1), Ordering::Relaxed);
    size >= ZEROED_TIER_THP_MIN_BYTES
        && ZEROED_TIER_SEEN
            .get(tier * 2)
            .is_some_and(|next| next.load(Ordering::Relaxed) >= ZEROED_TIER_SUCCESSORS_MIN)
}

#[cold]
#[inline(never)]
pub(crate) fn alloc_medium(size: usize, out_zeroed: Option<&mut bool>) -> *mut u8 {
    let slices = size.div_ceil(SLICE_SIZE) as u8;
    let home = thread_home_shard();
    let origin = if out_zeroed.is_some() {
        if size <= max_zeroed_slab_bytes() {
            crate::stats::stat!(on_heavy_zeroed_slab_hit);
            SliceOrigin::Ordinary
        } else if is_dense_zeroed_tier(size) {
            crate::stats::stat!(on_dense_tier_hit);
            SliceOrigin::Ordinary
        } else {
            SliceOrigin::Zeroed
        }
    } else {
        SliceOrigin::Ordinary
    };
    if origin == SliceOrigin::Zeroed {
        crate::stats::stat!(on_med_alloc_4k);
    } else {
        crate::stats::stat!(on_med_alloc_thp);
    }
    let Some((slab, virgin)) = seg_alloc_slices_aff(slices, CLASS_MEDIUM, None, home, origin)
    else {
        return alloc_large(size, SEG_SIZE, out_zeroed);
    };
    // SAFETY: `slab` was freshly carved from `seg_alloc_slices_aff`.
    unsafe {
        slab.set_block_size((usize::from(slices) << SLICE_SHIFT) as u32);
        slab.set_class_idx(CLASS_MEDIUM);
        slab.set_local_state(LocalState::None);
        slab.set_virgin(virgin);
        slab.set_nwords(0);
        slab.set_pool_shard(0);
        slab.owner().store(0, Ordering::Relaxed);
        slab.state_used().store(StateUsed::new(SlabState::Medium, 1).raw(), Ordering::Release);
        if let Some(flag) = out_zeroed {
            *flag = virgin;
        }
        slab.base_ptr(ARENA_BOUNDS.base.load(Ordering::Relaxed))
    }
}

#[cold]
#[inline(never)]
pub(crate) unsafe fn free_arena_slow(base_addr: usize, gslice: u32, ci: u8, ptr: *mut u8) {
    // SAFETY: `gslice < committed_slices` was verified by the caller.
    unsafe {
        let maps = arena_maps();
        if ci == CLASS_MEDIUM {
            // Medium spans are always returned at their head address (`head == gslice`).
            let slab = SlabPtr::new_unchecked(maps.all_slabs.add(gslice as usize));
            slab.state_used()
                .store(StateUsed::new(SlabState::FreeSlot, 0).raw(), Ordering::Release);
            seg_free_slices(gslice, slab.num_slices());
            return;
        }
        let head_slice = gslice - u32::from(*maps.slice_off.add(gslice as usize));
        let me = thread_owner_id();
        free_single_to_slab(TLS_HEAP.get(), me, base_addr, head_slice, ptr);
    }
}

#[cold]
#[inline(never)]
pub(crate) fn alloc_unowned_fallback(ci: usize, mut out_zeroed: Option<&mut bool>) -> *mut u8 {
    if !ensure_arena_init() {
        return alloc_large(CLASS_SIZES[ci] as usize, 16, out_zeroed);
    }

    let mut mask = CLASS_PARTIAL_SHARDS[ci].load(Ordering::Relaxed);
    while mask != 0 {
        let sh = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        // SAFETY: `sh < SHARDS` and `ci < NUM_CLASSES`.
        let ptr = unsafe { try_alloc_from_pool(sh, ci, out_zeroed.as_deref_mut()) };
        if !ptr.is_null() {
            return ptr;
        }
    }

    carve_shared_detached_slab(ci, 0, 0, out_zeroed)
}

// === Owner active-slab acquisition, batch flush, and thread-exit teardown hooks ===

pub(crate) unsafe fn acquire_active_slab(heap: *mut Heap, ci: usize) -> Option<SlabPtr> {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        let me = (*heap).owner_id;

        if let Some(cur_active) = (*heap).active[ci] {
            let used = StateUsed::from_raw(cur_active.state_used().load(Ordering::Acquire)).used();
            if used < u32::from(cur_active.capacity()) {
                return Some(cur_active);
            }
            if let Some(reclaimed) = retire_exhausted_active(heap, ci, cur_active, me) {
                return Some(reclaimed);
            }
        }

        while let Some(par) = partial_list_pop_front(heap, ci) {
            let used = StateUsed::from_raw(par.state_used().load(Ordering::Acquire)).used();
            if used < u32::from(par.capacity()) {
                if used == 0 {
                    par.reset_empty_reuse();
                }
                par.set_local_state(LocalState::Active);
                (*heap).active[ci] = Some(par);
                return Some(par);
            }
            par.set_local_state(LocalState::Full);
            full_list_push_front(heap, ci, par);
        }

        let mut probed = 0u32;
        let mut cand = (*heap).full_tail[ci];
        while let Some(slab) = cand
            && probed < 4
        {
            let prev = slab.prev();
            let used = StateUsed::from_raw(slab.state_used().load(Ordering::Acquire)).used();
            let cap = u32::from(slab.capacity());
            if used < detach_partial_thresh(cap) {
                full_list_remove(heap, ci, slab);
                if used == 0 {
                    slab.reset_empty_reuse();
                }
                slab.set_local_state(LocalState::Active);
                (*heap).active[ci] = Some(slab);
                return Some(slab);
            }
            cand = prev;
            probed += 1;
        }

        let home_u8 = (*heap).home_shard;
        let home = usize::from(home_u8);

        if let Some(adopted) = adopt_any_partial_slab(home, ci, me) {
            adopted.set_local_state(LocalState::Active);
            (*heap).active[ci] = Some(adopted);
            return Some(adopted);
        }

        let slices = CLASS_SLAB_SLICES[ci];
        let seg_hint = if ci < TCACHE_CLASSES { Some(&mut (*heap).cur_seg_idx) } else { None };
        let Some((fresh, _virgin)) =
            seg_alloc_slices_aff(slices, ci as u8, seg_hint, home, SliceOrigin::Ordinary)
        else {
            // Last-resort cross-shard partial adoption under tight `RLIMIT_AS` before falling back
            // to 2 MiB `alloc_large`.
            if let Some(adopted) = adopt_any_partial_slab(home, ci, me) {
                adopted.set_local_state(LocalState::Active);
                (*heap).active[ci] = Some(adopted);
                return Some(adopted);
            }
            return None;
        };
        init_fresh_slab(fresh, ci, me, home_u8, SlabState::Owned, 0, LocalState::Active);
        (*heap).active[ci] = Some(fresh);
        Some(fresh)
    }
}

#[cold]
#[inline(never)]
pub(crate) unsafe fn free_single_to_slab(
    heap: *mut Heap,
    me: usize,
    base_addr: usize,
    head_slice: u32,
    ptr: *mut u8,
) {
    // SAFETY: `head_slice` is a valid slab head slice index in `all_slabs`.
    unsafe {
        let slab = SlabPtr::new_unchecked(arena_maps().all_slabs.add(head_slice as usize));
        let meta =
            SlabMeta::read_before_free(slab, usize::from(slab.class_idx()), slab.global_slice());
        let is_mine = me != 0 && slab.owner().load(Ordering::Relaxed) == me;

        let off = ptr.addr() - (base_addr + ((meta.gslice as usize) << SLICE_SHIFT));
        let idx = (((off as u64) * u64::from(CLASS_INV_MUL[usize::from(meta.ci)])) >> 32) as usize;
        let bits = slab.bitmap_for(meta.gslice);
        (*bits.add(idx >> 6)).fetch_or(1u64 << (idx & 63), Ordering::Release);

        let old = StateUsed::from_raw(slab.state_used().fetch_sub(1, Ordering::AcqRel));
        finish_slab_free(heap, slab, meta, is_mine, old, 1);
    }
}

#[inline(never)]
pub(crate) unsafe fn flush_batch_same_class(
    heap: *mut Heap,
    me: usize,
    ci: usize,
    ptrs: *const *mut u8,
    count: usize,
) {
    let base_addr = ARENA_BOUNDS.base.load(Ordering::Relaxed).addr();
    // SAFETY: Caller guarantees `ci < TCACHE_CLASSES`.
    unsafe {
        debug_assert!(ci < TCACHE_CLASSES);
        assert_unchecked(ci < TCACHE_CLASSES);
    }
    let inv = u64::from(CLASS_INV_MUL[ci]);
    let mut heads = AlignedHeads([u32::MAX; 32]);
    let mut raw_offs = [0u32; 32];
    // For `ci < 15` (`nw > 2`, proved by `const assert!` in `classes.rs`), zero one 256 B scratch
    // buffer once per flush and reset only touched words on publish — avoiding per-pointer branches
    // and bounds checks without zeroing anything for `nw <= 2` classes (`ci >= 15`).
    let mut wmasks = MaybeUninit::<[u64; MAX_SLAB_BITMAP_WORDS]>::uninit();
    if ci < 15 {
        // SAFETY: `wmasks` is valid writable stack storage of 32 `u64`s.
        unsafe {
            wmasks.as_mut_ptr().write_bytes(0, 1);
        }
    }

    // SAFETY: `ptrs` holds `count <= 32` valid arena pointers of class `ci`.
    unsafe {
        let maps = arena_maps();
        let all_slabs = maps.all_slabs;
        let all_bitmaps = maps.all_bitmaps;
        let slice_off = maps.slice_off;

        if CLASS_SLAB_SLICES[ci] == 1 {
            // 1-slice classes (`16..=8192 B` except `4096 B`, plus `10880 B`) always have
            // `slice_off == 0`, skipping the `slice_off` memory lookup completely.
            for slot in 0..count {
                let rel = (*ptrs.add(slot)).addr() - base_addr;
                heads.0[slot] = (rel >> SLICE_SHIFT) as u32;
                raw_offs[slot] = (rel & (SLICE_SIZE - 1)) as u32;
            }
        } else {
            for slot in 0..count {
                let rel = (*ptrs.add(slot)).addr() - base_addr;
                let gs = (rel >> SLICE_SHIFT) as u32;
                let head_slice = gs - u32::from(*slice_off.add(gs as usize));
                heads.0[slot] = head_slice;
                raw_offs[slot] = (rel - ((head_slice as usize) << SLICE_SHIFT)) as u32;
            }
        }

        let head_vec = HeadVec::load(&heads);
        let mut rem_mask: u32 = if count >= 32 { u32::MAX } else { (1u32 << count) - 1 };

        while rem_mask != 0 {
            let first_slot = rem_mask.trailing_zeros() as usize;
            let head_slice = heads.0[first_slot];
            let slab = SlabPtr::new_unchecked(all_slabs.add(head_slice as usize));

            let meta = SlabMeta::read_before_free(slab, ci, head_slice);
            let nw = slab.nwords();
            let is_mine = me != 0 && slab.owner().load(Ordering::Relaxed) == me;

            let match_mask = head_vec.match_mask(head_slice, count, rem_mask);
            rem_mask &= !match_mask;

            if rem_mask != 0 {
                let next_head = heads.0[rem_mask.trailing_zeros() as usize] as usize;
                prefetch_slab_write(all_slabs, all_bitmaps, next_head, nw);
            }

            // Publish freed slot bits with `Release` BEFORE decrementing `state_used` (`AcqRel`) so
            // any refilling owner that observes `reuse_budget = bump_idx - used > 0` via `Acquire`
            // on `state_used` is guaranteed to see the set bitmap bits.
            let batch_k = apply_slab_bitmap_batch(
                slab,
                head_slice,
                ci < 15,
                all_bitmaps,
                &raw_offs,
                inv,
                match_mask,
                wmasks.as_mut_ptr(),
            );

            let old = StateUsed::from_raw(
                slab.state_used().fetch_sub(u64::from(batch_k), Ordering::AcqRel),
            );
            finish_slab_free(heap, slab, meta, is_mine, old, batch_k);
        }
    }
}

pub(crate) unsafe fn abandon_chain(ci: usize, mut chain: Option<SlabPtr>) {
    // SAFETY: Calling thread is tearing down its own TLS slab chains.
    unsafe {
        while let Some(cur) = chain {
            chain = cur.next();
            cur.set_next(None);
            cur.set_prev(None);
            cur.set_local_state(LocalState::None);
            cur.owner().store(0, Ordering::Relaxed);
            detach_owned_slab_unlinked(cur, ci);
        }
    }
}

// === Private lock-free detached-slab state machine ===
//
// `state_used` packs `(SlabState << 32) | used` and achieves ABA-free lifecycle transitions without
// generation counters via unique transition election:
// 1. `Owned` (`owner != 0`): owned by one thread's TLS lists. Remote frees `fetch_or(Release)` the
//    bitmap and `fetch_sub(k, AcqRel)` `state_used` without touching any list or lock.
// 2. `DetachedFull` (`owner == 0`, not in any pool, `used >= detach_partial_thresh(cap)`):
//    uniquely the thread whose `fetch_sub` crosses `before >= thresh && after < thresh` enters
//    `settle_first_detached_free`, locks `pool.lock`, and publishes `DetachedPartial` (or retires
//    directly to `FreeSlot` if `used == 0`).
// 3. `DetachedPartial` (`owner == 0`, linked in `SHARD_POOLS[pool_shard][ci]`): frees with
//    `after > 0` finish lock-free (`0` mutex operations). Uniquely the thread whose `fetch_sub`
//    observes `after == 0` enters `retire_detached_partial`, locks `pool.lock`, unlinks the slab,
//    and frees its slices. Because `pool_adopt_locked` holds `pool.lock`, refuses `used == 0`, and
//    uses `CAS(DetachedPartial|used -> Owned|used)`, adoption and `after == 0` retirement are
//    mutually exclusive.

/// Immutable slab fields captured BEFORE `state_used.fetch_sub` so post-free transitions never
/// read descriptor fields that another thread could recycle concurrently. Packed to 8 bytes so it
/// passes in a single register across cold transition calls.
#[repr(C)]
#[derive(Clone, Copy)]
struct SlabMeta {
    gslice: u32,
    cap: u16,
    ci: u8,
    nslices: u8,
}

const _: () = assert!(size_of::<SlabMeta>() == 8);

impl SlabMeta {
    #[inline]
    unsafe fn read_before_free(slab: SlabPtr, ci: usize, gslice: u32) -> Self {
        // SAFETY: `slab` is guaranteed live until the caller's `fetch_sub`.
        unsafe { Self { gslice, cap: slab.capacity(), ci: ci as u8, nslices: slab.num_slices() } }
    }
}

#[inline]
unsafe fn finish_slab_free(
    heap: *mut Heap,
    slab: SlabPtr,
    meta: SlabMeta,
    is_mine: bool,
    old: StateUsed,
    freed: u32,
) {
    let before = old.used();
    let after = before - freed;
    // SAFETY: Caller synchronized via `state_used.fetch_sub(freed, AcqRel)` and captured `meta` before it.
    unsafe {
        match old.state() {
            SlabState::Owned => {
                if is_mine
                    && (after == 0
                        || (slab.local_state() == LocalState::Full
                            && after < detach_partial_thresh(u32::from(meta.cap))))
                {
                    handle_owned_after_free(heap, slab, after, meta);
                }
            }
            SlabState::DetachedFull => {
                let thresh = detach_partial_thresh(u32::from(meta.cap));
                if before >= thresh && after < thresh {
                    settle_first_detached_free(slab, meta);
                }
            }
            SlabState::DetachedPartial => {
                if after == 0 {
                    retire_detached_partial(slab, meta);
                }
            }
            SlabState::FreeSlot | SlabState::Medium => {}
        }
    }
}

/// Publishes an unlinked `Owned` slab (`owner == 0`) under `pool.lock` as `DetachedFull`,
/// `DetachedPartial` (pushed onto `pool`), or `FreeSlot`. Returns `true` when the caller must
/// invoke `seg_free_slices` after unlocking `pool.lock`.
unsafe fn publish_detached_locked(
    pool: &ClassPool,
    sh: usize,
    ci: usize,
    slab: SlabPtr,
    cap: u32,
) -> bool {
    let thresh = detach_partial_thresh(cap);
    // SAFETY: Caller holds `pool.lock`, unlinked `slab`, and cleared `slab.owner = 0`.
    unsafe {
        let su_atom = slab.state_used();
        let mut cur = su_atom.load(Ordering::Acquire);
        loop {
            let used = StateUsed::from_raw(cur).used();
            if used == 0 {
                su_atom.store(StateUsed::new(SlabState::FreeSlot, 0).raw(), Ordering::Release);
                return true;
            }
            if used >= thresh {
                match su_atom.compare_exchange_weak(
                    cur,
                    StateUsed::new(SlabState::DetachedFull, used).raw(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return false,
                    Err(next) => {
                        cur = next;
                        continue;
                    }
                }
            }
            match su_atom.compare_exchange_weak(
                cur,
                StateUsed::new(SlabState::DetachedPartial, used).raw(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    pool_push_locked(pool, sh, ci, slab);
                    return false;
                }
                Err(next) => cur = next,
            }
        }
    }
}

unsafe fn detach_owned_slab_unlinked(slab: SlabPtr, ci: usize) {
    // SAFETY: Caller unlinked `slab` from its TLS list and cleared `slab.owner = 0`.
    unsafe {
        let cap = u32::from(slab.capacity());
        let thresh = detach_partial_thresh(cap);
        let gslice = slab.global_slice();
        let nslices = slab.num_slices();
        let su_atom = slab.state_used();

        let mut cur = su_atom.load(Ordering::Acquire);
        loop {
            let cur_used = StateUsed::from_raw(cur).used();
            if cur_used == 0 {
                su_atom.store(StateUsed::new(SlabState::FreeSlot, 0).raw(), Ordering::Release);
                seg_free_slices(gslice, nslices);
                return;
            }
            if cur_used < thresh {
                break;
            }
            match su_atom.compare_exchange_weak(
                cur,
                StateUsed::new(SlabState::DetachedFull, cur_used).raw(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(next) => cur = next,
            }
        }

        let sh = slab.pool_shard();
        let pool = &SHARD_POOLS[sh][ci];
        pool.lock.lock();
        let retire = publish_detached_locked(pool, sh, ci, slab, cap);
        pool.lock.unlock();
        if retire {
            seg_free_slices(gslice, nslices);
        }
    }
}

#[cold]
#[inline(never)]
unsafe extern "rust-cold" fn settle_first_detached_free(slab: SlabPtr, meta: SlabMeta) {
    // SAFETY: Elected unique thread that decremented `DetachedFull` across `detach_partial_thresh`.
    unsafe {
        let ci = usize::from(meta.ci);
        debug_assert!(ci < NUM_CLASSES);
        assert_unchecked(ci < NUM_CLASSES);
        let su_atom = slab.state_used();
        if StateUsed::from_raw(su_atom.load(Ordering::Acquire)).used() == 0 {
            su_atom.store(StateUsed::new(SlabState::FreeSlot, 0).raw(), Ordering::Release);
            seg_free_slices(meta.gslice, meta.nslices);
            return;
        }
        let sh = slab.pool_shard();
        let pool = &SHARD_POOLS[sh][ci];
        pool.lock.lock();
        let retire = publish_detached_locked(pool, sh, ci, slab, u32::from(meta.cap));
        pool.lock.unlock();
        if retire {
            seg_free_slices(meta.gslice, meta.nslices);
        }
    }
}

#[cold]
#[inline(never)]
unsafe extern "rust-cold" fn retire_detached_partial(slab: SlabPtr, meta: SlabMeta) {
    crate::stats::stat!(on_slab_lockfree_retire);
    // SAFETY: Elected unique thread that decremented `DetachedPartial` to `after == 0`.
    unsafe {
        let ci = usize::from(meta.ci);
        debug_assert!(ci < NUM_CLASSES);
        assert_unchecked(ci < NUM_CLASSES);
        let sh = slab.pool_shard();
        let pool = &SHARD_POOLS[sh][ci];
        pool.lock.lock();
        pool_remove_locked(pool, sh, ci, slab);
        slab.state_used().store(StateUsed::new(SlabState::FreeSlot, 0).raw(), Ordering::Release);
        pool.lock.unlock();
        seg_free_slices(meta.gslice, meta.nslices);
    }
}

#[cold]
#[inline(never)]
unsafe extern "rust-cold" fn handle_owned_after_free(
    heap: *mut Heap,
    slab: SlabPtr,
    after: u32,
    meta: SlabMeta,
) {
    // SAFETY: Calling thread verified `is_mine` (`slab.owner == heap.owner_id`).
    unsafe {
        let ci = usize::from(meta.ci);
        debug_assert!(ci < NUM_CLASSES);
        assert_unchecked(ci < NUM_CLASSES);
        let lst = slab.local_state();
        if after == 0 {
            if lst == LocalState::Full {
                full_list_remove(heap, ci, slab);
            } else if lst == LocalState::Partial {
                partial_list_remove(heap, ci, slab);
            } else if (*heap).active[ci] == Some(slab) {
                if CLASS_SIZES[ci] <= WARM_ACTIVE_MAX_SIZE {
                    slab.reset_empty_reuse();
                    return;
                }
                (*heap).active[ci] = None;
            }
            slab.set_local_state(LocalState::None);
            slab.owner().store(0, Ordering::Relaxed);
            slab.state_used()
                .store(StateUsed::new(SlabState::FreeSlot, 0).raw(), Ordering::Release);
            seg_free_slices(meta.gslice, meta.nslices);
            return;
        }

        if lst == LocalState::Full && after < detach_partial_thresh(u32::from(meta.cap)) {
            full_list_remove(heap, ci, slab);
            slab.set_local_state(LocalState::Partial);
            partial_list_push_back(heap, ci, slab);
        }
    }
}

// === Private pool, list, initialization, and slot-take helpers ===

#[inline]
unsafe fn partial_list_push_back(heap: *mut Heap, ci: usize, slab: SlabPtr) {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        slab.set_next(None);
        let tail = (*heap).partial_tail[ci];
        slab.set_prev(tail);
        if let Some(tail_slab) = tail {
            tail_slab.set_next(Some(slab));
        } else {
            (*heap).partial[ci] = Some(slab);
        }
        (*heap).partial_tail[ci] = Some(slab);
    }
}

#[inline]
unsafe fn partial_list_pop_front(heap: *mut Heap, ci: usize) -> Option<SlabPtr> {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        let slab = (*heap).partial[ci]?;
        let next = slab.next();
        (*heap).partial[ci] = next;
        if let Some(next_slab) = next {
            next_slab.set_prev(None);
        } else {
            (*heap).partial_tail[ci] = None;
        }
        slab.set_prev(None);
        slab.set_next(None);
        Some(slab)
    }
}

#[inline]
unsafe fn partial_list_remove(heap: *mut Heap, ci: usize, slab: SlabPtr) {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        let prev = slab.prev();
        let next = slab.next();
        if let Some(prev_slab) = prev {
            prev_slab.set_next(next);
        } else if (*heap).partial[ci] == Some(slab) {
            (*heap).partial[ci] = next;
        }
        if let Some(next_slab) = next {
            next_slab.set_prev(prev);
        } else if (*heap).partial_tail[ci] == Some(slab) {
            (*heap).partial_tail[ci] = prev;
        }
        slab.set_prev(None);
        slab.set_next(None);
    }
}

#[inline]
unsafe fn list_push(head: *mut Option<SlabPtr>, slab: SlabPtr) {
    // SAFETY: Caller holds `pool.lock`.
    unsafe {
        slab.set_prev(None);
        let old = *head;
        slab.set_next(old);
        if let Some(old_slab) = old {
            old_slab.set_prev(Some(slab));
        }
        *head = Some(slab);
    }
}

#[inline]
unsafe fn list_remove(head: *mut Option<SlabPtr>, slab: SlabPtr) {
    // SAFETY: Caller holds `pool.lock`.
    unsafe {
        let prev = slab.prev();
        let next = slab.next();
        if let Some(prev_slab) = prev {
            prev_slab.set_next(next);
        } else if *head == Some(slab) {
            *head = next;
        }
        if let Some(next_slab) = next {
            next_slab.set_prev(prev);
        }
        slab.set_prev(None);
        slab.set_next(None);
    }
}

#[inline]
unsafe fn full_list_push_front(heap: *mut Heap, ci: usize, slab: SlabPtr) {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        slab.set_prev(None);
        let old = (*heap).full_head[ci];
        slab.set_next(old);
        if let Some(old_slab) = old {
            old_slab.set_prev(Some(slab));
        } else {
            (*heap).full_tail[ci] = Some(slab);
        }
        (*heap).full_head[ci] = Some(slab);
        (*heap).full_count[ci] += 1;
    }
}

#[inline]
unsafe fn full_list_remove(heap: *mut Heap, ci: usize, slab: SlabPtr) {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        let prev = slab.prev();
        let next = slab.next();
        if let Some(prev_slab) = prev {
            prev_slab.set_next(next);
        } else if (*heap).full_head[ci] == Some(slab) {
            (*heap).full_head[ci] = next;
        }
        if let Some(next_slab) = next {
            next_slab.set_prev(prev);
        } else if (*heap).full_tail[ci] == Some(slab) {
            (*heap).full_tail[ci] = prev;
        }
        slab.set_prev(None);
        slab.set_next(None);
        (*heap).full_count[ci] -= 1;
    }
}

#[inline]
unsafe fn full_list_pop_tail(heap: *mut Heap, ci: usize) -> Option<SlabPtr> {
    // SAFETY: Calling thread owns `heap`.
    unsafe {
        let slab = (*heap).full_tail[ci]?;
        full_list_remove(heap, ci, slab);
        Some(slab)
    }
}

#[inline]
unsafe fn pool_push_locked(pool: &ClassPool, sh: usize, ci: usize, slab: SlabPtr) {
    // SAFETY: Caller holds `pool.lock`, which serializes all writers to `pool.count`.
    unsafe {
        list_push(pool.head.get(), slab);
        let prev = pool.count.load(Ordering::Relaxed);
        pool.count.store(prev + 1, Ordering::Relaxed);
        if prev == 0 {
            CLASS_PARTIAL_SHARDS[ci].fetch_or(1u32 << sh, Ordering::Relaxed);
        }
    }
}

#[inline]
unsafe fn pool_remove_locked(pool: &ClassPool, sh: usize, ci: usize, slab: SlabPtr) {
    // SAFETY: Caller holds `pool.lock`, which serializes all writers to `pool.count`.
    unsafe {
        list_remove(pool.head.get(), slab);
        let prev = pool.count.load(Ordering::Relaxed);
        pool.count.store(prev - 1, Ordering::Relaxed);
        if prev == 1 {
            CLASS_PARTIAL_SHARDS[ci].fetch_and(!(1u32 << sh), Ordering::Relaxed);
        }
    }
}

unsafe fn pool_adopt_locked(
    pool: &ClassPool,
    sh: usize,
    ci: usize,
    new_owner: usize,
) -> Option<SlabPtr> {
    // SAFETY: Caller holds `pool.lock`.
    unsafe {
        let mut cursor = *pool.head.get();
        while let Some(slab) = cursor {
            let adopted = slab
                .state_used()
                .try_update(Ordering::AcqRel, Ordering::Acquire, |raw| {
                    let parsed = StateUsed::from_raw(raw);
                    let used = parsed.used();
                    (parsed.state() == SlabState::DetachedPartial && used != 0)
                        .then(|| StateUsed::new(SlabState::Owned, used).raw())
                })
                .is_ok();
            if adopted {
                pool_remove_locked(pool, sh, ci, slab);
                slab.owner().store(new_owner, Ordering::Relaxed);
                return Some(slab);
            }
            cursor = slab.next();
        }
        None
    }
}

#[inline]
fn pool_try_adopt_shard(sh: usize, ci: usize, new_owner: usize) -> Option<SlabPtr> {
    let pool = &SHARD_POOLS[sh][ci];
    if pool.count.load(Ordering::Relaxed) == 0 {
        return None;
    }
    pool.lock.lock();
    // SAFETY: Protected by `pool.lock`.
    unsafe {
        let slab = pool_adopt_locked(pool, sh, ci, new_owner);
        pool.lock.unlock();
        slab
    }
}

fn adopt_any_partial_slab(home: usize, ci: usize, me: usize) -> Option<SlabPtr> {
    let mask = CLASS_PARTIAL_SHARDS[ci].load(Ordering::Relaxed);
    if mask == 0 {
        return None;
    }
    if (mask & (1u32 << home)) != 0
        && let Some(own) = pool_try_adopt_shard(home, ci, me)
    {
        crate::stats::stat!(on_slab_adopt, ci, crate::stats::AdoptKind::OwnShard);
        return Some(own);
    }
    let mut rem = mask & !(1u32 << home);
    while rem != 0 {
        let other = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        if let Some(adopted) = pool_try_adopt_shard(other, ci, me) {
            crate::stats::stat!(on_slab_adopt, ci, crate::stats::AdoptKind::LivePeer);
            return Some(adopted);
        }
    }
    None
}

unsafe fn try_detach_full_or_reclaim(
    heap: *mut Heap,
    ci: usize,
    slab: SlabPtr,
    me: usize,
) -> Option<SlabPtr> {
    // SAFETY: Calling thread owns `heap` and unlinked `slab`.
    unsafe {
        let cap = u32::from(slab.capacity());
        let thresh = detach_partial_thresh(cap);
        let su_atom = slab.state_used();
        slab.set_local_state(LocalState::None);
        // Clear `owner` before attempting `Owned|cur_used -> DetachedFull|cur_used`: once the CAS
        // succeeds, a concurrent remote free may elect itself to settle/retire the detached slab.
        slab.owner().store(0, Ordering::Relaxed);
        let mut cur = su_atom.load(Ordering::Acquire);
        loop {
            let cur_used = StateUsed::from_raw(cur).used();
            if cur_used < thresh {
                if cur_used == 0 {
                    slab.reset_empty_reuse();
                }
                slab.owner().store(me, Ordering::Relaxed);
                slab.set_local_state(LocalState::Active);
                (*heap).active[ci] = Some(slab);
                return Some(slab);
            }
            match su_atom.compare_exchange_weak(
                cur,
                StateUsed::new(SlabState::DetachedFull, cur_used).raw(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return None,
                Err(next) => cur = next,
            }
        }
    }
}

unsafe fn retire_exhausted_active(
    heap: *mut Heap,
    ci: usize,
    slab: SlabPtr,
    me: usize,
) -> Option<SlabPtr> {
    // SAFETY: Calling thread owns `heap` and `slab` was `(*heap).active[ci]`.
    unsafe {
        (*heap).active[ci] = None;
        let retain_cap = u16::from(CLASS_FULL_RETAIN[ci]);
        if retain_cap > 0 {
            slab.set_local_state(LocalState::Full);
            full_list_push_front(heap, ci, slab);
            if (*heap).full_count[ci] > retain_cap
                && let Some(evict) = full_list_pop_tail(heap, ci)
            {
                let eu = StateUsed::from_raw(evict.state_used().load(Ordering::Acquire)).used();
                let cap = u32::from(evict.capacity());
                if eu < detach_partial_thresh(cap) {
                    if eu == 0 {
                        evict.reset_empty_reuse();
                    }
                    evict.set_local_state(LocalState::Active);
                    (*heap).active[ci] = Some(evict);
                    return Some(evict);
                }
                return try_detach_full_or_reclaim(heap, ci, evict, me);
            }
            return None;
        }
        try_detach_full_or_reclaim(heap, ci, slab, me)
    }
}

#[inline]
unsafe fn init_fresh_slab(
    slab: SlabPtr,
    ci: usize,
    owner: usize,
    pool_sh: u8,
    init_state: SlabState,
    init_used: u32,
    local_st: LocalState,
) {
    let bs = CLASS_SIZES[ci];
    crate::stats::stat!(on_slab_carve, ci);
    // SAFETY: `slab` was freshly carved from `seg_alloc_slices_aff` with `slice_and_cnt` and virgin flag set.
    unsafe {
        let slices = slab.num_slices();
        let cap = ((usize::from(slices) << SLICE_SHIFT) / (bs as usize)) as u16;
        let nw = cap.div_ceil(64) as u8;
        slab.set_next(None);
        slab.set_prev(None);
        slab.set_block_size(bs);
        slab.set_bump_idx(init_used as u16);
        slab.set_capacity(cap);
        slab.set_class_idx(ci as u8);
        slab.set_local_state(local_st);
        slab.set_nwords(nw);
        slab.set_pool_shard(pool_sh);
        slab.clear_bitmap();
        slab.owner().store(owner, Ordering::Relaxed);
        slab.state_used().store(StateUsed::new(init_state, init_used).raw(), Ordering::Release);
    }
}

unsafe fn slab_take_one_owned(slab: SlabPtr, mut out_zeroed: Option<&mut bool>) -> *mut u8 {
    let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
    // SAFETY: Caller exclusively owns `slab` (`TLS_HEAP` or under `pool.lock` adoption).
    unsafe {
        let su_atom = slab.state_used();
        let used = StateUsed::from_raw(su_atom.load(Ordering::Acquire)).used();
        let bump_idx = u32::from(slab.bump_idx());
        let cap = u32::from(slab.capacity());
        let bump_budget = cap - bump_idx;
        let reuse_budget = bump_idx - used;
        let bs = slab.block_size() as usize;

        // Prefer virgin bump slots when the caller (`calloc`/`alloc_zeroed`) wants zeroed memory.
        if let Some(flag) = out_zeroed.as_deref_mut()
            && slab.is_virgin()
            && bump_budget > 0
        {
            slab.set_bump_idx((bump_idx + 1) as u16);
            su_atom.fetch_add(1, Ordering::Relaxed);
            *flag = true;
            return slab.base_ptr(base_ptr).add((bump_idx as usize) * bs);
        }

        if reuse_budget > 0 {
            let bits = slab.bitmap_for(slab.global_slice());
            let nw = usize::from(slab.nwords());
            for word in 0..nw {
                let avail = (*bits.add(word)).load(Ordering::Relaxed);
                if avail == 0 {
                    continue;
                }
                let bit = avail.trailing_zeros() as usize;
                (*bits.add(word)).fetch_and(!(1u64 << bit), Ordering::Acquire);
                su_atom.fetch_add(1, Ordering::Relaxed);
                if let Some(flag) = out_zeroed {
                    *flag = false;
                }
                return slab.base_ptr(base_ptr).add(((word << 6) + bit) * bs);
            }
        }

        if bump_budget > 0 {
            slab.set_bump_idx((bump_idx + 1) as u16);
            su_atom.fetch_add(1, Ordering::Relaxed);
            if let Some(flag) = out_zeroed {
                *flag = slab.is_virgin();
            }
            return slab.base_ptr(base_ptr).add((bump_idx as usize) * bs);
        }

        ptr::null_mut()
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal bitmap batch applier shares caller-hoisted pointers and reusable scratch buffer"
)]
unsafe fn apply_slab_bitmap_batch(
    slab: SlabPtr,
    head_slice: u32,
    ext_bitmap: bool,
    all_bitmaps: *mut AtomicU64,
    raw_offs: &[u32; 32],
    inv: u64,
    match_mask: u32,
    wmasks_ptr: *mut [u64; MAX_SLAB_BITMAP_WORDS],
) -> u32 {
    let batch_k = match_mask.count_ones();
    // SAFETY: `slab` and `all_bitmaps` are valid committed descriptors for `head_slice`; when
    // `ext_bitmap` is true (`ci < 15`, `nw > 2`), `wmasks_ptr` points to zeroed stack storage.
    unsafe {
        if ext_bitmap {
            let bits = all_bitmaps.add((head_slice as usize) * BITMAP_WORDS_PER_SLICE);
            let wmasks = &mut *wmasks_ptr;
            let mut touched_words = 0u32;
            let mut pending = match_mask;
            while pending != 0 {
                let slot = pending.trailing_zeros() as usize;
                pending &= pending - 1;
                let idx = ((u64::from(raw_offs[slot]) * inv) >> 32) as usize;
                let word = (idx >> 6) & (MAX_SLAB_BITMAP_WORDS - 1);
                wmasks[word] |= 1u64 << (idx & 63);
                touched_words |= 1u32 << word;
            }
            let mut tw = touched_words;
            while tw != 0 {
                let word = tw.trailing_zeros() as usize;
                tw &= tw - 1;
                let mask = wmasks[word];
                wmasks[word] = 0;
                (*bits.add(word)).fetch_or(mask, Ordering::Release);
            }
        } else {
            let mut m0 = 0u64;
            let mut m1 = 0u64;
            let mut pending = match_mask;
            while pending != 0 {
                let slot = pending.trailing_zeros() as usize;
                pending &= pending - 1;
                let idx = ((u64::from(raw_offs[slot]) * inv) >> 32) as u32;
                let bit = 1u64 << (idx & 63);
                if (idx & 64) == 0 {
                    m0 |= bit;
                } else {
                    m1 |= bit;
                }
            }
            let ib = slab.inline_bits();
            if m0 != 0 {
                (*ib).fetch_or(m0, Ordering::Release);
            }
            if m1 != 0 {
                (*ib.add(1)).fetch_or(m1, Ordering::Release);
            }
        }
    }
    batch_k
}
