//! Per-thread `local-exec` TLS pointer stacks (`tbin`), staggered 4 KiB-backed `tbin_pool`,
//! batch refill/flush, and thread-exit teardown.

use core::cell::{SyncUnsafeCell, UnsafeCell};
use core::ffi::c_void;
use core::hint::{assert_unchecked, likely, unlikely};
use core::ptr;
use core::sync::atomic::Ordering;

use crate::classes::{
    CLASS_BATCH_N, CLASS_SIZES, MAX_TBIN_CHUNKS, NUM_CLASSES, SEG_SIZE, SHARDS, SLICE_SHIFT,
    StateUsed, TBIN_ACTIVE_MASK, TBIN_BATCH_N, TBIN_KEEP_N, TBIN_MASK, TBIN_SLOT_BYTES,
    TBIN_SLOTS_PER_CHUNK, TBIN_STRIDE, TCACHE_CLASSES,
};
use crate::large::alloc_large;
use crate::os::{
    ARENA_BOUNDS, AlignedMutex, EXIT_KEY, EXIT_KEY_OK, ErrnoGuard, MmapReserve, NEXT_OWNER_ID,
    ThpPolicy, arena_maps, ensure_arena_init, os_mmap_aligned, page_size, round_up_pow2,
};
use crate::segment::NEXT_THREAD_ORDINAL;
use crate::slab::{
    SlabPtr, abandon_chain, acquire_active_slab, alloc_unowned_fallback, flush_batch_same_class,
    free_single_to_slab,
};

// === Per-thread TLS heap (hot `top[TCACHE_CLASSES]` at offset 0; raw-pointer projection only) ===

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum InitState {
    Uninit = 0,
    Registering = 1,
    Ready = 2,
    Failed = 3,
    Teardown = 4,
}

#[derive(Clone, Copy)]
enum TbinBacking {
    None,
    Pool { chunk: u8, slot: u8 },
    FallbackMmap,
}

#[repr(C, align(64))]
pub(crate) struct Heap {
    // Raw `*mut *mut u8` (not `Option<NonNull<_>>`) is intentional: uninitialized `null` (`0`)
    // shares the single `(top & TBIN_ACTIVE_MASK) != 0` `test` instruction with empty/full bins
    // so `<malloc>` and `<free>` need no separate TLS-init null check.
    pub top: [*mut *mut u8; TCACHE_CLASSES],
    pub owner_id: usize,
    pub tbin_base: *mut *mut u8,
    pub active: [Option<SlabPtr>; NUM_CLASSES],
    pub partial: [Option<SlabPtr>; NUM_CLASSES],
    pub partial_tail: [Option<SlabPtr>; NUM_CLASSES],
    pub full_head: [Option<SlabPtr>; NUM_CLASSES],
    pub full_tail: [Option<SlabPtr>; NUM_CLASSES],
    pub full_count: [u16; NUM_CLASSES],
    pub cur_seg_idx: u32,
    init_state: InitState,
    tbin_backing: TbinBacking,
    pub home_shard: u8,
}

const _: () = assert!(core::mem::offset_of!(Heap, top) == 0);

impl Heap {
    pub(crate) const UNINIT: Self = Self {
        top: [ptr::null_mut(); TCACHE_CLASSES],
        owner_id: 0,
        tbin_base: ptr::null_mut(),
        active: [None; NUM_CLASSES],
        partial: [None; NUM_CLASSES],
        partial_tail: [None; NUM_CLASSES],
        full_head: [None; NUM_CLASSES],
        full_tail: [None; NUM_CLASSES],
        full_count: [0; NUM_CLASSES],
        cur_seg_idx: u32::MAX,
        init_state: InitState::Uninit,
        tbin_backing: TbinBacking::None,
        home_shard: 0,
    };
}

#[thread_local]
pub(crate) static TLS_HEAP: UnsafeCell<Heap> = UnsafeCell::new(Heap::UNINIT);

pub(crate) static TBIN_POOL_LOCK: AlignedMutex = AlignedMutex::new();

// === Fast-path `tbin` pop, push, and realloc swap ===

#[inline(always)]
pub(crate) unsafe fn tls_top_slot(ci: usize) -> *mut *mut *mut u8 {
    // SAFETY: Caller guarantees `ci < TCACHE_CLASSES`; raw projection into thread-local
    // `TLS_HEAP.top[ci]` avoids forming `&mut Heap`.
    unsafe { (&raw mut (*TLS_HEAP.get()).top).cast::<*mut *mut u8>().add(ci) }
}

/// Pops one cached pointer from `TLS_HEAP.top[ci]` in a single `TBIN_ACTIVE_MASK` test.
#[inline(always)]
pub(crate) unsafe fn try_pop(ci: usize) -> Option<*mut u8> {
    // Each 512 B-aligned `tbin` reserves offset 0 and starts at offset 8, so both uninitialized
    // `top == null` (`0 & 0x1F0 == 0`) and empty `top == base + 8` (`8 & 0x1F0 == 0`) fail
    // `(top & 0x1F0) != 0` in one `test` instruction with no TLS-init branch.
    // SAFETY: Caller guarantees `ci < TCACHE_CLASSES`.
    unsafe {
        let slot = tls_top_slot(ci);
        let top = *slot;
        if likely((top.addr() & TBIN_ACTIVE_MASK) != 0) {
            let next_top = top.sub(1);
            *slot = next_top;
            return Some(*next_top);
        }
    }
    None
}

/// Pushes one pointer onto `TLS_HEAP.top[ci]` when the thread bin is initialized and non-full.
#[inline(always)]
pub(crate) unsafe fn try_push(ci: usize, ptr: *mut u8) -> bool {
    // `next_top = top + 8`: when `top == null` (uninitialized TLS), `next_top == 8` (`& 0x1F0 == 0`);
    // when the bin is full (`offset 504`), `next_top` crosses the 512 B boundary (`& 0x1F0 == 0`).
    // Otherwise `top` is in `8..=496` and `next_top` is already computed for `*slot = next_top`.
    // Caller passes `ptr` re-derived from `ARENA_BOUNDS.base` so recycled slots retain full
    // arena provenance for subsequent allocations in the same size class.
    // SAFETY: Caller guarantees `ci < TCACHE_CLASSES`.
    unsafe {
        let slot = tls_top_slot(ci);
        let top = *slot;
        let next_top = top.wrapping_add(1);
        if likely((next_top.addr() & TBIN_ACTIVE_MASK) != 0) {
            *top = ptr;
            *slot = next_top;
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn thread_owner_id() -> usize {
    // SAFETY: Thread-local raw scalar read; `0` whenever thread heap is uninitialized or torn down.
    unsafe { (*TLS_HEAP.get()).owner_id }
}

#[inline]
pub(crate) fn thread_home_shard() -> usize {
    // SAFETY: Thread-local raw scalar read.
    unsafe {
        let heap = TLS_HEAP.get();
        if (*heap).init_state == InitState::Ready { usize::from((*heap).home_shard) } else { 0 }
    }
}

#[inline(always)]
pub(crate) fn ensure_thread_init() -> bool {
    // SAFETY: Thread-local scalar read of calling thread's `init_state`.
    if likely(unsafe { (*TLS_HEAP.get()).init_state } == InitState::Ready) {
        return true;
    }
    ensure_thread_init_slow()
}

#[cold]
#[inline(never)]
extern "rust-cold" fn ensure_thread_init_slow() -> bool {
    // SAFETY: Accessing calling thread's `TLS_HEAP` exclusively via raw pointers.
    unsafe {
        let heap = TLS_HEAP.get();
        if (*heap).init_state != InitState::Uninit {
            return false;
        }
        let _guard = ErrnoGuard::new();
        if !ensure_arena_init() || !EXIT_KEY_OK.load(Ordering::Relaxed) {
            (*heap).init_state = InitState::Failed;
            return false;
        }
        (*heap).init_state = InitState::Registering;
        let exit_key = *EXIT_KEY.get();
        if libc::pthread_setspecific(exit_key, heap.cast::<c_void>()) != 0 {
            (*heap).init_state = InitState::Failed;
            return false;
        }
        let (mem, backing) = tbin_pool_alloc();
        if mem.is_null() {
            libc::pthread_setspecific(exit_key, ptr::null());
            (*heap).init_state = InitState::Failed;
            return false;
        }
        (*heap).owner_id = NEXT_OWNER_ID.fetch_add(1, Ordering::Relaxed);
        (*heap).tbin_base = mem;
        (*heap).tbin_backing = backing;
        (*heap).cur_seg_idx = u32::MAX;
        for ci in 0..TCACHE_CLASSES {
            let bin_base = mem.byte_add(ci * TBIN_STRIDE);
            (*heap).top[ci] = bin_base.add(1);
        }
        let ord = NEXT_THREAD_ORDINAL.fetch_add(1, Ordering::Relaxed);
        // Keep frontend ordinals `0..=1` isolated: threads with `ord >= 32` wrap only
        // across worker shards `2..SHARDS` and never alias frontend shards `0..=1`.
        let sh = if ord < 2 { ord as u8 } else { (2 + ((ord as usize - 2) % (SHARDS - 2))) as u8 };
        (*heap).home_shard = sh;
        (*heap).init_state = InitState::Ready;
        true
    }
}

// === Cold `tbin` refill, flush, and thread-exit teardown ===

#[cold]
#[inline(never)]
pub(crate) unsafe extern "C" fn tbin_refill(ci: usize) -> *mut u8 {
    crate::stats::stat!(on_tbin_refill, ci);
    if !ensure_thread_init() {
        return alloc_unowned_fallback(ci, None);
    }
    // SAFETY: `ensure_thread_init()` succeeded; calling thread exclusively owns `TLS_HEAP`.
    unsafe {
        debug_assert!(ci < TCACHE_CLASSES);
        assert_unchecked(ci < TCACHE_CLASSES);
        let heap = TLS_HEAP.get();
        let top = (*heap).top[ci];
        if unlikely((top.addr() & TBIN_ACTIVE_MASK) != 0) {
            let new_top = top.sub(1);
            (*heap).top[ci] = new_top;
            return *new_top;
        }

        let Some(slab) = acquire_active_slab(heap, ci) else {
            return alloc_large(CLASS_SIZES[ci] as usize, 16, None);
        };

        let want = usize::from(CLASS_BATCH_N[ci]).max(2);
        let base_ptr = ARENA_BOUNDS.base.load(Ordering::Relaxed);
        let slab_base = slab.base_ptr(base_ptr);
        let bs = slab.block_size() as usize;
        let su_atom = slab.state_used();

        let used = StateUsed::from_raw(su_atom.load(Ordering::Acquire)).used() as usize;
        let bump_idx = usize::from(slab.bump_idx());
        let cap = usize::from(slab.capacity());
        let bump_budget = cap - bump_idx;
        let reuse_budget = bump_idx - used;
        let dst = top;

        if bump_budget > 0 && reuse_budget == 0 {
            let take = bump_budget.min(want);
            slab.set_bump_idx((bump_idx + take) as u16);
            su_atom.fetch_add(take as u64, Ordering::Relaxed);

            // Return the lowest address immediately and push the remaining `take - 1` slots into
            // the LIFO `tbin` in descending order so subsequent fast-path pops yield strictly
            // ascending memory addresses for hardware L1/L2 stream prefetchers.
            let first = slab_base.add(bump_idx * bs);
            let cached = take - 1;
            fill_bump_ptrs_desc(dst, first, cached, bs);
            (*heap).top[ci] = dst.add(cached);
            return first;
        }

        let mut idxs = [0u16; TBIN_BATCH_N];
        let mut cnt = 0usize;
        if reuse_budget > 0 {
            let need_reuse = reuse_budget.min(want);
            let bits = slab.bitmap_for(slab.global_slice());
            let nw = usize::from(slab.nwords());
            let mut word = 0usize;
            while word < nw && cnt < need_reuse {
                let mut avail = (*bits.add(word)).load(Ordering::Relaxed);
                if avail != 0 {
                    let orig = avail;
                    let base_bit = (word << 6) as u16;
                    while avail != 0 && cnt < need_reuse {
                        let bit = avail.trailing_zeros() as u16;
                        avail &= avail - 1;
                        debug_assert!(cnt < TBIN_BATCH_N);
                        assert_unchecked(cnt < TBIN_BATCH_N);
                        idxs[cnt] = base_bit + bit;
                        cnt += 1;
                    }
                    let take_mask = orig ^ avail;
                    (*bits.add(word)).fetch_and(!take_mask, Ordering::Acquire);
                }
                word += 1;
            }
        }

        if cnt < want && bump_budget > 0 {
            let extra = (want - cnt).min(bump_budget);
            for k in 0..extra {
                debug_assert!(cnt < TBIN_BATCH_N);
                assert_unchecked(cnt < TBIN_BATCH_N);
                idxs[cnt] = (bump_idx + k) as u16;
                cnt += 1;
            }
            slab.set_bump_idx((bump_idx + extra) as u16);
        }

        if unlikely(cnt == 0) {
            return ptr::null_mut();
        }
        debug_assert!(cnt <= TBIN_BATCH_N);
        assert_unchecked(cnt <= TBIN_BATCH_N);

        su_atom.fetch_add(cnt as u64, Ordering::Relaxed);
        let first = slab_base.add(usize::from(idxs[0]) * bs);
        let cached = cnt - 1;
        for idx in 0..cached {
            *dst.add(idx) = slab_base.add(usize::from(idxs[cnt - 1 - idx]) * bs);
        }
        (*heap).top[ci] = dst.add(cached);
        first
    }
}

#[cold]
#[inline(never)]
pub(crate) unsafe fn tbin_flush_and_push(ci: usize, ptr: *mut u8) {
    if !ensure_thread_init() {
        let base_addr = ARENA_BOUNDS.base.load(Ordering::Relaxed).addr();
        let gs = ((ptr.addr() - base_addr) >> SLICE_SHIFT) as u32;
        // SAFETY: `ptr` is a valid arena pointer so `slice_off[gs]` is committed.
        unsafe {
            let head_slice = gs - u32::from(*arena_maps().slice_off.add(gs as usize));
            free_single_to_slab(TLS_HEAP.get(), 0, base_addr, head_slice, ptr);
        }
        return;
    }

    // SAFETY: `ensure_thread_init()` succeeded; calling thread owns `TLS_HEAP`.
    unsafe {
        debug_assert!(ci < TCACHE_CLASSES);
        assert_unchecked(ci < TCACHE_CLASSES);
        let heap = TLS_HEAP.get();
        let top = (*heap).top[ci];
        let next_top = top.wrapping_add(1);
        if unlikely((next_top.addr() & TBIN_ACTIVE_MASK) != 0) {
            *top = ptr;
            (*heap).top[ci] = next_top;
            return;
        }

        let me = (*heap).owner_id;
        crate::stats::stat!(on_tbin_flush);
        let bin_base = top.with_addr(top.addr() & !TBIN_MASK);
        let slots = bin_base.add(1);

        // Flush directly from `slots[0..TBIN_BATCH_N]` (`flush_batch_same_class` never reads
        // `TLS_HEAP.top` or re-enters `malloc`/`free`), then slide the kept tail down and push `ptr`.
        flush_batch_same_class(heap, me, ci, slots, TBIN_BATCH_N);
        ptr::copy_nonoverlapping(slots.add(TBIN_BATCH_N), slots, TBIN_KEEP_N);
        *slots.add(TBIN_KEEP_N) = ptr;
        (*heap).top[ci] = slots.add(TBIN_KEEP_N + 1);
    }
}

#[cold]
pub(crate) unsafe extern "C" fn thread_exit(_unused: *mut c_void) {
    let _guard = ErrnoGuard::new();
    // SAFETY: Calling thread is exiting; raw pointer projections avoid `&mut Heap` aliasing.
    unsafe {
        let heap = TLS_HEAP.get();
        let me = (*heap).owner_id;
        (*heap).init_state = InitState::Teardown;
        (*heap).owner_id = 0;

        for ci in 0..TCACHE_CLASSES {
            let top = (*heap).top[ci];
            (*heap).top[ci] = ptr::null_mut();
            if !top.is_null() {
                let bin_base = top.with_addr(top.addr() & !TBIN_MASK);
                let slots = bin_base.add(1);
                let count = top.offset_from_unsigned(slots);
                let mut pos = 0usize;
                while pos < count {
                    let chunk = (count - pos).min(32);
                    flush_batch_same_class(heap, me, ci, slots.add(pos), chunk);
                    pos += chunk;
                }
            }
        }

        for ci in 0..NUM_CLASSES {
            let act = (*heap).active[ci].take();
            let par = (*heap).partial[ci].take();
            (*heap).partial_tail[ci] = None;
            let ful = (*heap).full_head[ci].take();
            (*heap).full_tail[ci] = None;
            (*heap).full_count[ci] = 0;

            if let Some(act) = act {
                act.set_next(None);
                act.set_prev(None);
                abandon_chain(ci, Some(act));
            }
            abandon_chain(ci, par);
            abandon_chain(ci, ful);
        }

        (*heap).cur_seg_idx = u32::MAX;
        if !(*heap).tbin_base.is_null() {
            tbin_pool_free((*heap).tbin_backing, (*heap).tbin_base);
            (*heap).tbin_base = ptr::null_mut();
            (*heap).tbin_backing = TbinBacking::None;
        }
    }
}

// === Shared 4 KiB-backed `tbin_pool` & descending pointer fill ===

#[derive(Clone, Copy)]
struct TbinChunk {
    mem: *mut u8,
    free_mask: u64,
}

struct TbinPool {
    chunks: [TbinChunk; MAX_TBIN_CHUNKS],
    count: usize,
}

// SAFETY: Accessed exclusively while holding `TBIN_POOL_LOCK`.
unsafe impl Sync for TbinPool {}

static TBIN_POOL: SyncUnsafeCell<TbinPool> = SyncUnsafeCell::new(TbinPool {
    chunks: [TbinChunk { mem: ptr::null_mut(), free_mask: 0 }; MAX_TBIN_CHUNKS],
    count: 0,
});

#[cold]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "TBIN_STRIDE == 512 >= 8 guarantees pointer alignment for tbin slots"
)]
fn tbin_pool_alloc() -> (*mut *mut u8, TbinBacking) {
    TBIN_POOL_LOCK.lock();
    // SAFETY: Protected by `TBIN_POOL_LOCK`.
    unsafe {
        let pool = &mut *TBIN_POOL.get();
        for idx in 0..pool.count {
            let mask = pool.chunks[idx].free_mask;
            if mask != 0 {
                let slot = mask.trailing_zeros() as u8;
                pool.chunks[idx].free_mask = mask & !(1u64 << slot);
                let ptr =
                    pool.chunks[idx].mem.add(usize::from(slot) * TBIN_SLOT_BYTES).cast::<*mut u8>();
                TBIN_POOL_LOCK.unlock();
                return (ptr, TbinBacking::Pool { chunk: idx as u8, slot });
            }
        }
        if pool.count < MAX_TBIN_CHUNKS {
            let mem = os_mmap_aligned(
                SEG_SIZE,
                SEG_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                MmapReserve::Commit,
                ThpPolicy::Normal,
            );
            if !mem.is_null() {
                let idx = pool.count;
                pool.count += 1;
                let all_bits = if TBIN_SLOTS_PER_CHUNK == 64 {
                    u64::MAX
                } else {
                    (1u64 << TBIN_SLOTS_PER_CHUNK) - 1
                };
                pool.chunks[idx] = TbinChunk { mem, free_mask: all_bits & !1u64 };
                TBIN_POOL_LOCK.unlock();
                return (mem.cast::<*mut u8>(), TbinBacking::Pool { chunk: idx as u8, slot: 0 });
            }
        }
        TBIN_POOL_LOCK.unlock();
    }

    let fb = os_mmap_aligned(
        TBIN_SLOT_BYTES,
        TBIN_STRIDE,
        libc::PROT_READ | libc::PROT_WRITE,
        MmapReserve::Commit,
        ThpPolicy::Normal,
    );
    if fb.is_null() {
        (ptr::null_mut(), TbinBacking::None)
    } else {
        (fb.cast::<*mut u8>(), TbinBacking::FallbackMmap)
    }
}

#[cold]
unsafe fn tbin_pool_free(backing: TbinBacking, base: *mut *mut u8) {
    match backing {
        TbinBacking::Pool { chunk, slot } => {
            TBIN_POOL_LOCK.lock();
            // SAFETY: Protected by `TBIN_POOL_LOCK`; `chunk` and `slot` were issued by `tbin_pool_alloc`.
            unsafe {
                let pool = &mut *TBIN_POOL.get();
                pool.chunks[usize::from(chunk)].free_mask |= 1u64 << slot;
                TBIN_POOL_LOCK.unlock();
            }
        }
        TbinBacking::FallbackMmap => {
            if !base.is_null() {
                let len = round_up_pow2(TBIN_SLOT_BYTES, page_size());
                // SAFETY: Fallback mapping rounded to OS page granularity by `os_mmap_aligned`.
                unsafe {
                    libc::munmap(base.cast::<c_void>(), len);
                }
            }
        }
        TbinBacking::None => {}
    }
}

#[inline]
unsafe fn fill_bump_ptrs_desc(dst: *mut *mut u8, first: *mut u8, cached: usize, bs: usize) {
    // SAFETY: `dst` has space for `cached` pointers and `first..first + (cached+1)*bs` lies in the slab;
    // pointer induction via `add`/`wrapping_sub` preserves full `mmap` pointer provenance across all ISAs.
    unsafe {
        let mut cur = first.add(cached * bs);
        let mut idx = 0usize;
        while idx < cached {
            *dst.add(idx) = cur;
            cur = cur.wrapping_sub(bs);
            idx += 1;
        }
    }
}
