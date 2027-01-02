//! Size-class geometry, compile-time lookup tables, and packed slab state types.

use core::hint::likely;

const _: () = assert!(size_of::<usize>() == 8, "sigmalloc requires a 64-bit target pointer width",);

pub(crate) const MAX_ALLOC_SIZE: usize = 0x7FFF_FFFF_FFFF_FFFF;

// === Thread-local bin geometry (staggered 23,040 B per thread in 4 KiB-backed pool) ===

// Each 512 B (`64`-pointer) `tbin` reserves slot 0 (`offset 0`) as a boundary pad and stores up to
// `62` pointers in slots `1..=62` (`top` in `offset 8..=504`). Masking with `TBIN_ACTIVE_MASK`
// (`0x1F0`) tests bits 4..8 in a single `test` instruction:
// - Pop:  `(top & 0x1F0) != 0` is false for `top == null` (`0`) and empty (`offset 8`), true for `16..=504`.
// - Push: `((top + 8) & 0x1F0) != 0` is false for `top == null` (`0 + 8 = 8`) and full (`504 + 8 = 512`),
//         true for `8..=496`, while computing `next_top = top + 8` ready to store.
pub(crate) const TBIN_STRIDE: usize = 512;
pub(crate) const TBIN_MASK: usize = TBIN_STRIDE - 1;
pub(crate) const TBIN_ACTIVE_MASK: usize = TBIN_MASK & !0x0F; // 0x1F0
pub(crate) const TBIN_SLOTS_PER_BIN: usize = TBIN_STRIDE / size_of::<*mut u8>();
pub(crate) const TBIN_USABLE_CAP: usize = TBIN_SLOTS_PER_BIN - 2; // 62
pub(crate) const TBIN_BATCH_N: usize = TBIN_STRIDE >> 4; // 32
pub(crate) const TBIN_KEEP_N: usize = TBIN_USABLE_CAP - TBIN_BATCH_N; // 30

const _: () = assert!(TBIN_KEEP_N <= TBIN_BATCH_N);
const _: () = assert!(TBIN_BATCH_N <= 32);
const _: () = assert!(TBIN_STRIDE.is_power_of_two() && TBIN_STRIDE >= 32);
const _: () = assert!(TBIN_ACTIVE_MASK == (TBIN_MASK & !(2 * size_of::<*mut u8>() - 1)));

// 45 * 512 = 23,040 B (odd multiple of 512 B) rotates consecutive thread slots across all
// power-of-two L1d set phases (8 phases at 4 KiB/way on x86-64, 32 phases at 16 KiB/way on
// Neoverse V2) so sibling threads avoid set aliasing on hot `tbin[ci]`, while 64 slots fit in one
// 2 MiB chunk.
pub(crate) const TBIN_SLOT_BYTES: usize = ((TCACHE_CLASSES + 1) | 1) * TBIN_STRIDE;
pub(crate) const TBIN_SLOTS_PER_CHUNK: usize = 64;
pub(crate) const MAX_TBIN_CHUNKS: usize = 64;

const _: () = assert!(TBIN_SLOT_BYTES * TBIN_SLOTS_PER_CHUNK <= SEG_SIZE);

// === Arena & 2 MiB THP segment geometry ===

pub(crate) const SEG_SHIFT: u32 = 21;
pub(crate) const SEG_SIZE: usize = 1 << SEG_SHIFT; // 2 MiB
pub(crate) const SEG_MASK: usize = SEG_SIZE - 1;

pub(crate) const SLICE_SHIFT: u32 = 15;
pub(crate) const SLICE_SIZE: usize = 1 << SLICE_SHIFT; // 32 KiB
pub(crate) const SLICES_PER_SEG: usize = 64;

// Step-down ladder for `RLIMIT_AS`-constrained environments: 64G -> 16G -> 4G -> 1G -> 256M.
pub(crate) const CANDIDATE_ARENA_SEGS: [u32; 5] = [32_768, 8_192, 2_048, 512, 128];
pub(crate) const MAX_ARENA_SEGS: usize = 32_768;
pub(crate) const MAX_ARENA_SLICES: usize = MAX_ARENA_SEGS * SLICES_PER_SEG;

const _: () = assert!(MAX_ARENA_SLICES == SEG_SIZE);

pub(crate) const BITMAP_WORDS_PER_SLICE: usize = 32;
pub(crate) const MAX_SLAB_BITMAP_WORDS: usize = 32;

// 64 slices = full 2 MiB, routing exact 2 MiB arenas through the segment pool.
pub(crate) const MEDIUM_MAX_SLICES: usize = 64;
pub(crate) const MEDIUM_MAX_BYTES: usize = MEDIUM_MAX_SLICES << SLICE_SHIFT;
pub(crate) const DRAIN_BATCH_CAP: usize = 32; // Per-iteration stack batch for outside-lock HWM drain

// Adaptive 4 KiB / 2 MiB THP policy thresholds and alloc-only empty-segment slack caps.
pub(crate) const SLAB_THP_STARTUP_SEGS: u32 = 6; // 12 MiB ceiling keeping post-Med4K short-crate tail slabs on 4K
pub(crate) const SLAB_THP_DENSE_MIN_SEGS: u32 = 3; // Early THP from 4th slab seg when slab growth outruns Med4K
pub(crate) const EMPTY_THP_LARGE_MIN_SEGS: u32 = 64; // 128 MiB: switch empty-THP drain cap from small to large builds
pub(crate) const EMPTY_THP_CAP_SMALL: u32 = 2; // Alloc-time empty 2 MiB THP drain cap below 128 MiB peak slabs
pub(crate) const EMPTY_THP_CAP_LARGE: u32 = 4; // Alloc-time empty 2 MiB THP drain cap at/above 128 MiB peak slabs
pub(crate) const DIRTY_EMPTY_4K_CAP: u32 = 16; // Alloc-time dirty empty 4K drain cap before segment allocation
pub(crate) const STARTUP_COLLAPSE_SEGS: u32 = 128; // 256 MiB: collapse dense startup 4K slab segments on heavy builds
pub(crate) const WORKER_SHARD_EXPAND_SEGS: u32 = 64; // 1 worker seg shard <128 MiB, 4 shards >=128 MiB
pub(crate) const CALLOC_HEAVY_THP_MIN_SEGS: u32 = 80; // 160 MiB live slabs before <=64 KiB zeroed allocs use THP slabs
pub(crate) const META_THP_MIN_SEGS: u32 = 256; // 512 MiB: upgrade & MADV_COLLAPSE all_slabs[0..2M]
pub(crate) const CALLOC_MED4K_MAX_THP_BYTES: usize = 8448;
pub(crate) const CALLOC_HEAVY_MAX_THP_BYTES: usize = 65_536;

// `VecCache` buckets are `4096 * slot_size << tier` bytes with 4-byte-aligned slots.
pub(crate) const ZEROED_TIER_UNIT: usize = 16 << 10;
pub(crate) const ZEROED_TIER_THP_MIN_BYTES: usize = 96 << 10;
pub(crate) const ZEROED_TIER_SUCCESSORS_MIN: u8 = 6;

/// Retains in-place `realloc` capacity for `< 128 B` slots or `> 50%` utilization (`new_size > old_cap / 2`),
/// shrinking `>= 2x` oversized allocations without moving normal `(50%, 100%]` post-doubling trims.
#[inline(always)]
pub(crate) const fn should_retain_on_shrink(old_cap: usize, new_size: usize) -> bool {
    new_size <= old_cap && (old_cap < 128 || new_size > (old_cap >> 1))
}

pub(crate) const SHARDS: usize = 32;
pub(crate) const EFF_SHARDS: usize = 6; // Effective segment shards 0..=5 (1=frontend, 2..=5=workers)

pub(crate) const MAX_SLAB_CLASS_BYTES: usize = 49_152;
pub(crate) const NUM_CLASSES: usize = 52;
pub(crate) const TCACHE_CLASSES: usize = 44;
pub(crate) const CLASS_MEDIUM: u8 = 0xFF;
pub(crate) const LUT_MAX_SIZE: usize = 8448;
pub(crate) const LUT_LEN: usize = (LUT_MAX_SIZE - 256) >> 6; // 128 B = exact 2 x 64 B cache lines

pub(crate) const WARM_ACTIVE_MAX_SIZE: u32 = 256;

// === Typed slab lifecycle states & packed `state_used` word ===

/// Lifecycle state stored in the upper bits of `Slab::state_used`.
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlabState {
    FreeSlot = 0,
    Owned = 1,
    DetachedFull = 2,
    DetachedPartial = 3,
    Medium = 4,
}

/// Owner-private TLS list membership stored in the low nibble of `Slab::local_flags`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalState {
    None = 0,
    Active = 1,
    Partial = 2,
    Full = 3,
}

impl LocalState {
    pub(crate) const MASK: u8 = 0x0F;

    #[inline]
    pub(crate) const fn from_flags(flags: u8) -> Self {
        match flags & Self::MASK {
            1 => Self::Active,
            2 => Self::Partial,
            3 => Self::Full,
            _ => Self::None,
        }
    }

    #[inline]
    pub(crate) const fn bits(self) -> u8 {
        self as u8
    }
}

pub(crate) const SLAB_FLAG_VIRGIN: u8 = 0x10;

/// Packed `(SlabState << 32) | used` word stored atomically in `Slab::state_used`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateUsed(u64);

impl StateUsed {
    #[inline]
    pub(crate) const fn new(state: SlabState, used: u32) -> Self {
        Self(((state as u64) << 32) | (used as u64))
    }

    #[inline]
    pub(crate) const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub(crate) const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub(crate) const fn used(self) -> u32 {
        self.0 as u32
    }

    #[inline]
    pub(crate) const fn state(self) -> SlabState {
        match (self.0 >> 32) as u32 {
            1 => SlabState::Owned,
            2 => SlabState::DetachedFull,
            3 => SlabState::DetachedPartial,
            4 => SlabState::Medium,
            _ => SlabState::FreeSlot,
        }
    }
}

// === 52 size classes (16B steps <=256 B; 100% 64B-aligned >256 B) ===

// 52 classes sized for live-peak RSS, allocation-flow waste, and zero 64 B cache-line splits above
// 256 B while preserving LLVM `DenseMap` `512*k + 8` and `1024*k + 16` trailer ceilings (`1600`,
// `2176`, `2688`, `3264`, `8448`). Full 64 B alignment above 256 B shrinks `SIZE_LUT` to 128 B
// (exact 2 x 64 B cache lines) and lets `GlobalAlloc` serve `align <= 64 && size > 256` directly.
pub(crate) static CLASS_SIZES: [u32; NUM_CLASSES] = [
    16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 320, 384, 448, 512,
    576, 640, 768, 832, 896, 1024, 1088, 1152, 1344, 1536, 1600, 1792, 2048, 2176, 2304, 2688,
    2944, 3264, 4096, 4672, 5440, 6528, 8192, 8448, 9344, 10880, 12928, 16384, 21824, 24576, 32768,
    49152,
];

// Exact 32-bit reciprocal `ceil(2^32 / bs)`: for every valid intra-slab offset `off = idx * bs`
// (`idx < 2048` for 1-slice classes, `idx <= 15` for multi-slice classes), `(off * inv) >> 32 == idx`
// with zero division instructions on the batch-free path.
const fn build_inv_mul() -> [u32; NUM_CLASSES] {
    let mut out = [0u32; NUM_CLASSES];
    let mut idx = 0;
    while idx < NUM_CLASSES {
        let bs = CLASS_SIZES[idx] as u64;
        out[idx] = ((1u64 << 32).div_ceil(bs)) as u32;
        idx += 1;
    }
    out
}

pub(crate) static CLASS_INV_MUL: [u32; NUM_CLASSES] = build_inv_mul();

// Jointly solved slab-slice counts: 1 slice (32 KiB) for `16..=8192 B` (except `4096 B` -> 2
// slices = 16 LLVM `BumpPtrAllocator` pages), 1 slice for `10880 B` (3 objs, 99.6% fit), 2 slices
// (64 KiB) for `8448`, `9344`, `12928`, `16384`, `21824`, `32768 B`, and 3 slices (96 KiB) for
// `24576` and `49152 B` (100% fit).
pub(crate) static CLASS_SLAB_SLICES: [u8; NUM_CLASSES] = [
    // 0..16: 16..=256 B
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 16..38: 320..=3264 B
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    // 38..44: 4096(2), 4672(1), 5440(1), 6528(1), 8192(1), 8448(2)
    2, 1, 1, 1, 1, 2,
    // 44..52: 9344(2), 10880(1), 12928(2), 16384(2), 21824(2), 24576(3), 32768(2), 49152(3)
    2, 1, 2, 2, 2, 3, 2, 3,
];

/// Returns true when `malloc_fast`, `calloc_impl`, `realloc_impl`, and `realloc_rust` natively
/// satisfy `align` for `size` (all classes are >=16 B aligned; classes >256 B, medium spans, and
/// large mappings are >=64 B aligned).
#[inline(always)]
pub(crate) const fn is_naturally_aligned(size: usize, align: usize) -> bool {
    align <= 16 || (align <= 64 && size > 256)
}

/// Rounds a small (`<= 256 B`) over-aligned (`<= 256 B`) request up to a 16 B-grid class multiple.
#[inline(always)]
pub(crate) const fn round_small_aligned(size: usize, align: usize) -> usize {
    if size == 0 { align } else { (size + align - 1) & !(align - 1) }
}

const fn class_batch_size(bs: u32) -> u8 {
    let batch = TBIN_BATCH_N as u8;
    if bs <= 256 {
        batch
    } else if bs <= 1088 {
        batch / 2
    } else {
        batch / 4
    }
}

const fn build_full_retain() -> [u8; NUM_CLASSES] {
    let mut out = [0u8; NUM_CLASSES];
    let mut idx = 0;
    while idx < TCACHE_CLASSES {
        out[idx] = class_batch_size(CLASS_SIZES[idx]) / 2;
        idx += 1;
    }
    out
}

pub(crate) static CLASS_FULL_RETAIN: [u8; NUM_CLASSES] = build_full_retain();

const fn build_batch_n() -> [u8; TCACHE_CLASSES] {
    let mut out = [0u8; TCACHE_CLASSES];
    let mut idx = 0;
    while idx < TCACHE_CLASSES {
        out[idx] = class_batch_size(CLASS_SIZES[idx]);
        idx += 1;
    }
    out
}

pub(crate) static CLASS_BATCH_N: [u8; TCACHE_CLASSES] = build_batch_n();

/// 64-byte-aligned 128-byte lookup table mapping `257..=8448 B` into `16..TCACHE_CLASSES`
/// across exactly two L1d cache lines.
#[repr(C, align(64))]
pub(crate) struct AlignedSizeLut([u8; LUT_LEN]);

const fn build_size_lut() -> AlignedSizeLut {
    let mut lut = [0u8; LUT_LEN];
    let mut bucket = 0usize;
    let mut ci = 16usize;
    while bucket < LUT_LEN {
        let req = 257 + (bucket << 6);
        while req > CLASS_SIZES[ci] as usize {
            ci += 1;
        }
        assert!(ci < TCACHE_CLASSES);
        lut[bucket] = ci as u8;
        bucket += 1;
    }
    AlignedSizeLut(lut)
}

pub(crate) static SIZE_LUT: AlignedSizeLut = build_size_lut();

const _: () = assert!(size_of::<AlignedSizeLut>() == 128);

const _: () = {
    let mut idx = 0;
    while idx < NUM_CLASSES {
        assert!(CLASS_SIZES[idx] >= 16 && CLASS_SIZES[idx].is_multiple_of(16));
        if idx < 16 {
            // `lut_class` (`m1 >> 4`) and `align <= 256` rounding rely on dense 16 B multiples in 0..16.
            assert!(CLASS_SIZES[idx] == ((idx + 1) * 16) as u32);
        } else {
            // `LUT64` (`(size - 257) >> 6`) and `GlobalAlloc` 64 B fast paths rely on 64 B multiples >256 B.
            assert!(CLASS_SIZES[idx].is_multiple_of(64));
        }
        if idx > 0 {
            assert!(CLASS_SIZES[idx] > CLASS_SIZES[idx - 1]);
            // Guarantees `!should_retain_on_shrink(CLASS_SIZES[idx], sz)` always maps to a
            // different class (`new_ci != idx`), eliminating the `new_ci != ci_idx` fast-path check.
            if CLASS_SIZES[idx] >= 128 {
                assert!(CLASS_SIZES[idx - 1] >= CLASS_SIZES[idx] / 2);
            }
        }
        let cap = ((CLASS_SLAB_SLICES[idx] as usize) << SLICE_SHIFT) / (CLASS_SIZES[idx] as usize);
        assert!(cap >= 2);
        // `flush_batch_same_class` relies on `nw > 2` iff `idx < 15` (`bs <= 240 B`).
        assert!((cap.div_ceil(64) > 2) == (idx < 15));
        idx += 1;
    }
    assert!(CLASS_SIZES[TCACHE_CLASSES - 1] as usize == LUT_MAX_SIZE);
    assert!(CLASS_SIZES[NUM_CLASSES - 1] as usize == MAX_SLAB_CLASS_BYTES);
};

// === Fast size-to-class mapping ===

/// Maps any non-zero `tbin`-cached size (`1..=8448`) to its size-class index in `0..TCACHE_CLASSES`.
/// `size == 0` returns `None` and falls through to the cold slow path (`class_for_size_small(0) == Some(0)`).
#[inline(always)]
pub(crate) fn lut_class(size: usize) -> Option<usize> {
    let m1 = size.wrapping_sub(1);
    if likely(m1 < 256) {
        return Some(m1 >> 4);
    }
    let m257 = m1.wrapping_sub(256);
    if likely(m257 < LUT_MAX_SIZE - 256) {
        // SAFETY: Every class >256 B is a 64 B multiple and `m257 < 8192` implies
        // `(m257 >> 6) < 128 == LUT_LEN`.
        return Some(usize::from(unsafe { *SIZE_LUT.0.get_unchecked(m257 >> 6) }));
    }
    None
}

/// Maps any slab-backed size (`0..=49_152`) to its size-class index in `0..NUM_CLASSES`.
#[inline(always)]
pub(crate) fn class_for_size_small(size: usize) -> Option<usize> {
    if let Some(ci) = lut_class(size) {
        return Some(ci);
    }
    if size == 0 {
        return Some(0);
    }
    let mut ci = TCACHE_CLASSES;
    while ci < NUM_CLASSES {
        if size <= CLASS_SIZES[ci] as usize {
            return Some(ci);
        }
        ci += 1;
    }
    None
}
