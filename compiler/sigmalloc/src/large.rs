//! Large (`> 2 MiB`, or `align > 32 KiB` except exact `align == 2 MiB && size <= 2 MiB`)
//! open-addressed allocation table with tombstone-sweeping rehash, direct `mmap`/`munmap`
//! reclamation, foreign-pointer `abort()`, and cold `realloc`.

use core::cell::SyncUnsafeCell;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::classes::{
    CLASS_MEDIUM, CLASS_SIZES, MAX_ALLOC_SIZE, MEDIUM_MAX_BYTES, SEG_SHIFT, SEG_SIZE, SLICE_SIZE,
    should_retain_on_shrink,
};
use crate::os::{
    AlignedMutex, ErrnoGuard, MmapReserve, ThpPolicy, arena_maps, checked_round_up_pow2,
    ensure_arena_init, os_mmap_aligned, page_size, round_up_pow2, set_errno,
};
use crate::segment::{seg_drain_slack, seg_try_grow_medium};
use crate::slab::{SlabPtr, free_arena_slow};

pub(crate) static LARGE_LOCK: AlignedMutex = AlignedMutex::new();
pub(crate) static LARGE_THP_SEGS: AtomicUsize = AtomicUsize::new(0);

/// Origin of a live pointer entering cold `realloc`.
#[derive(Clone, Copy)]
pub(crate) enum ReallocSource {
    Arena { base_ptr: *mut u8, gslice: usize, class_tag: u8 },
    Large,
}

// === Primary large allocation, free, usable-size, and cold `realloc` entry points ===

#[cold]
#[inline(never)]
pub(crate) fn alloc_large(
    mut size: usize,
    mut align: usize,
    out_zeroed: Option<&mut bool>,
) -> *mut u8 {
    // Establish `arena_init_once` before handing out any large pointer so a cross-thread `free_fast`
    // can never race with initial arena setup; reentrant calls inside `arena_init_once` return
    // `false` immediately via `IN_ARENA_INIT` without deadlocking.
    let _ = ensure_arena_init();
    let ps = page_size();
    if size > MAX_ALLOC_SIZE {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    if size == 0 {
        size = ps;
    }
    if align < SEG_SIZE {
        align = SEG_SIZE;
    }
    let Some(map_size) = checked_round_up_pow2(size, ps) else {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    };
    if map_size > MAX_ALLOC_SIZE {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }

    // Sparse `calloc`/`alloc_zeroed` large mappings stay on 4 KiB pages so untouched zeroed
    // regions do not fault whole 2 MiB huge pages; non-zeroed dense large mappings use THP.
    let thp = if out_zeroed.is_some() { ThpPolicy::Normal } else { ThpPolicy::Hugepage };
    let thp_segs = if thp == ThpPolicy::Hugepage { map_size.div_ceil(SEG_SIZE) } else { 0 };

    let ptr = os_mmap_aligned(
        map_size,
        align,
        libc::PROT_READ | libc::PROT_WRITE,
        MmapReserve::Commit,
        thp,
    );
    if ptr.is_null() {
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }

    // Tag bit 0 of page-aligned `map_size` (`>= 4096`) to record `LARGE_THP_SEGS` membership.
    let tagged_size = map_size | usize::from(thp_segs > 0);
    LARGE_LOCK.lock();
    // SAFETY: Protected by `LARGE_LOCK`.
    let ok = unsafe {
        let ok = large_tab_insert(&mut *LARGE_STATE.get(), ptr, tagged_size);
        LARGE_LOCK.unlock();
        ok
    };
    if !ok {
        // SAFETY: `ptr` was freshly mapped with `map_size`.
        unsafe {
            libc::munmap(ptr.cast::<c_void>(), map_size);
        }
        set_errno(libc::ENOMEM);
        return ptr::null_mut();
    }
    if thp_segs > 0 {
        LARGE_THP_SEGS.fetch_add(thp_segs, Ordering::Relaxed);
        // Nothing is faulted in yet, so draining here still precedes the RSS growth.
        seg_drain_slack();
        crate::stats::stat!(on_large_alloc_thp, map_size);
    } else {
        crate::stats::stat!(on_large_alloc_4k, map_size);
    }
    if let Some(flag) = out_zeroed {
        *flag = true;
    }
    ptr
}

#[cold]
#[inline(never)]
pub(crate) unsafe extern "C" fn free_large(ptr: *mut u8) {
    let _guard = ErrnoGuard::new();
    let map_size: usize;

    LARGE_LOCK.lock();
    // SAFETY: Protected by `LARGE_LOCK`.
    unsafe {
        let st = &mut *LARGE_STATE.get();
        let entry = large_tab_find(st, ptr);
        if entry.is_null() {
            // Any non-null pointer outside the committed arena must be a live large allocation;
            // an unknown address indicates a double-free or foreign-allocator pointer leak.
            LARGE_LOCK.unlock();
            libc::abort();
        }
        map_size = (*entry).map_size;
        (*entry).ptr = tombstone_ptr();
        st.count -= 1;
        LARGE_LOCK.unlock();
    }

    let tagged = map_size;
    let real_size = tagged & !1;
    if real_size > 0 {
        if (tagged & 1) != 0 {
            LARGE_THP_SEGS.fetch_sub(real_size.div_ceil(SEG_SIZE), Ordering::Relaxed);
            crate::stats::stat!(on_large_free_thp, real_size);
        } else {
            crate::stats::stat!(on_large_free_4k, real_size);
        }
        // SAFETY: `ptr` was removed from `large_tab` and is exclusively owned for unmapping.
        unsafe {
            libc::munmap(ptr.cast::<c_void>(), real_size);
        }
        crate::stats::stat!(on_munmap, real_size);
    }
}

#[cold]
#[inline(never)]
fn large_entry_ptr_and_size(ptr: *mut u8) -> (*mut u8, usize) {
    LARGE_LOCK.lock();
    // SAFETY: Protected by `LARGE_LOCK`.
    unsafe {
        let entry = large_tab_find(&*LARGE_STATE.get(), ptr);
        if entry.is_null() {
            LARGE_LOCK.unlock();
            libc::abort();
        }
        let orig = (*entry).ptr;
        let sz = (*entry).map_size & !1;
        LARGE_LOCK.unlock();
        (orig, sz)
    }
}

#[cold]
#[inline(never)]
#[cfg(any(feature = "c-api", feature = "test-prefix"))]
pub(crate) fn large_usable_size(ptr: *mut u8) -> usize {
    large_entry_ptr_and_size(ptr).1
}

#[cold]
#[inline(never)]
pub(crate) unsafe fn realloc_medium_or_large(
    old: *mut u8,
    size: usize,
    copy_cap: usize,
    src: ReallocSource,
) -> *mut u8 {
    // Re-derive in-place retained pointers from the allocator's backing pointer (`base_ptr` for
    // arena spans, original `mmap` entry pointer for large mappings) so Rust in-place growth
    // (`Allocator::grow`/`grow_zeroed`) exposes full provenance across the grown tail.
    let (old_cap, retained_ptr) = match src {
        ReallocSource::Arena { base_ptr, gslice, class_tag } => {
            let rebased = base_ptr.with_addr(old.addr());
            // SAFETY: `gslice < committed_slices` was verified by caller.
            unsafe {
                if class_tag == CLASS_MEDIUM {
                    // Medium spans always start at `head == gslice` without a `slice_off` lookup.
                    let slab = SlabPtr::new_unchecked(arena_maps().all_slabs.add(gslice));
                    let cap = slab.block_size() as usize;
                    if size <= cap && size > (cap >> 1) {
                        crate::stats::stat!(on_realloc_retain_shrink);
                        return rebased;
                    }
                    if size <= cap {
                        crate::stats::stat!(on_realloc_actual_shrink);
                    }
                    if size > cap && size <= MEDIUM_MAX_BYTES {
                        let need_slices = size.div_ceil(SLICE_SIZE) as u8;
                        if seg_try_grow_medium(slab, need_slices) {
                            crate::stats::stat!(on_med_grow_ok);
                            return rebased;
                        }
                        crate::stats::stat!(on_med_grow_fail);
                    }
                    (cap, rebased)
                } else {
                    let cap = CLASS_SIZES[usize::from(class_tag)] as usize;
                    if should_retain_on_shrink(cap, size) {
                        crate::stats::stat!(on_realloc_retain_shrink);
                        return rebased;
                    }
                    if size <= cap {
                        crate::stats::stat!(on_realloc_actual_shrink);
                    }
                    (cap, rebased)
                }
            }
        }
        ReallocSource::Large => {
            let (orig_ptr, cap) = large_entry_ptr_and_size(old);
            let ps = page_size();
            let req_rounded = round_up_pow2(size, ps);
            if size <= cap && req_rounded >= (cap >> 1) {
                return orig_ptr;
            }
            (cap, orig_ptr)
        }
    };

    let np = crate::imp::malloc_fast(size);
    if np.is_null() {
        // Under OOM, a shrinking `realloc` retains the valid old block rather than returning null.
        return if size <= old_cap { retained_ptr } else { ptr::null_mut() };
    }
    let copy_n = old_cap.min(copy_cap).min(size);
    if copy_n > 0 {
        // SAFETY: `np` and `retained_ptr` are disjoint live allocations; `retained_ptr` carries
        // full allocator-derived provenance for all `old_cap >= copy_n` readable bytes.
        unsafe {
            ptr::copy_nonoverlapping(retained_ptr, np, copy_n);
        }
    }
    // SAFETY: `retained_ptr` is a live allocation matching `src`.
    unsafe {
        match src {
            ReallocSource::Arena { base_ptr, gslice, class_tag } => {
                free_arena_slow(base_ptr.addr(), gslice as u32, class_tag, retained_ptr)
            }
            ReallocSource::Large => free_large(retained_ptr),
        }
    }
    np
}

// === Private open-addressed table state ===

#[derive(Clone, Copy)]
struct LargeEntry {
    ptr: *mut u8,
    map_size: usize,
}

const _: () = assert!(size_of::<LargeEntry>() == 16);

#[repr(C, align(64))]
struct LargeState {
    tab: *mut LargeEntry,
    cap: usize,
    count: usize,
    used: usize,
}

// SAFETY: Accessed exclusively while holding `LARGE_LOCK`.
unsafe impl Sync for LargeState {}

static LARGE_STATE: SyncUnsafeCell<LargeState> =
    SyncUnsafeCell::new(LargeState { tab: ptr::null_mut(), cap: 0, count: 0, used: 0 });

#[inline]
fn tombstone_ptr() -> *mut u8 {
    ptr::without_provenance_mut::<u8>(1)
}

#[inline]
fn ptr_hash(ptr: *mut u8) -> usize {
    let mut val = ptr.addr() >> SEG_SHIFT;
    val ^= val >> 16;
    val = val.wrapping_mul(0x7feb_352d);
    val ^= val >> 15;
    val = val.wrapping_mul(0x846c_a68b);
    val ^= val >> 16;
    val
}

unsafe fn large_tab_grow(st: &mut LargeState) -> bool {
    // Rehash in-place at the same capacity when tombstones pushed `used` to 50% while live `count`
    // is still below 25%, sweeping tombstones in O(cap) without unbounded table growth under churn.
    let new_cap = if st.cap == 0 {
        256
    } else if (st.count + 1) * 4 >= st.cap {
        st.cap * 2
    } else {
        st.cap
    };
    let bytes = new_cap * size_of::<LargeEntry>();
    // SAFETY: Anonymous committed zero-initialized mapping for open-addressed table.
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        set_errno(libc::ENOMEM);
        return false;
    }
    let nt = raw.cast::<LargeEntry>();
    let mask = new_cap - 1;
    let tomb = tombstone_ptr();

    // SAFETY: `st.tab` has `st.cap` entries and `nt` is freshly zero-mapped with `new_cap` entries.
    unsafe {
        for idx in 0..st.cap {
            let entry = *st.tab.add(idx);
            if !entry.ptr.is_null() && entry.ptr != tomb {
                let mut slot = ptr_hash(entry.ptr) & mask;
                while !(*nt.add(slot)).ptr.is_null() {
                    slot = (slot + 1) & mask;
                }
                *nt.add(slot) = entry;
            }
        }
        if !st.tab.is_null() {
            libc::munmap(st.tab.cast::<c_void>(), st.cap * size_of::<LargeEntry>());
        }
    }
    st.tab = nt;
    st.cap = new_cap;
    st.used = st.count;
    true
}

unsafe fn large_tab_insert(st: &mut LargeState, ptr: *mut u8, map_size: usize) -> bool {
    // SAFETY: Caller holds `LARGE_LOCK`.
    unsafe {
        if (st.tab.is_null() || (st.used + 1) * 2 >= st.cap) && !large_tab_grow(st) {
            return false;
        }
        let mask = st.cap - 1;
        let mut idx = ptr_hash(ptr) & mask;
        let mut first_tomb: Option<usize> = None;
        let tomb = tombstone_ptr();
        loop {
            let cur = (*st.tab.add(idx)).ptr;
            if cur.is_null() {
                break;
            }
            if cur == tomb && first_tomb.is_none() {
                first_tomb = Some(idx);
            }
            idx = (idx + 1) & mask;
        }
        let slot = if let Some(t_idx) = first_tomb {
            t_idx
        } else {
            st.used += 1;
            idx
        };
        *st.tab.add(slot) = LargeEntry { ptr, map_size };
        st.count += 1;
        true
    }
}

unsafe fn large_tab_find(st: &LargeState, ptr: *mut u8) -> *mut LargeEntry {
    if st.cap == 0 {
        return ptr::null_mut();
    }
    let mask = st.cap - 1;
    let mut idx = ptr_hash(ptr) & mask;
    // SAFETY: Caller holds `LARGE_LOCK`.
    unsafe {
        loop {
            let entry = st.tab.add(idx);
            let cur = (*entry).ptr;
            if cur.is_null() {
                return ptr::null_mut();
            }
            if cur == ptr {
                return entry;
            }
            idx = (idx + 1) & mask;
        }
    }
}
