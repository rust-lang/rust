//! Portable SIMD head-slice batch matching (with direct SSE2 fast path on `x86_64`) and
//! write-intent slab prefetching.

use core::hint::{Locality, prefetch_write};
use core::sync::atomic::AtomicU64;

use crate::classes::BITMAP_WORDS_PER_SLICE;
use crate::slab::Slab;

/// A 64-byte-aligned 32-element slab head-slice buffer for vectorized batch grouping.
#[repr(C, align(64))]
pub(crate) struct AlignedHeads(pub [u32; 32]);

/// Vectorized matcher over up to 32 slab head-slice indices borrowed from [`AlignedHeads`].
#[cfg(target_arch = "x86_64")]
pub(crate) struct HeadVec<'a> {
    heads: &'a AlignedHeads,
}

#[cfg(target_arch = "x86_64")]
impl<'a> HeadVec<'a> {
    #[inline]
    pub(crate) const fn load(heads: &'a AlignedHeads) -> Self {
        Self { heads }
    }

    #[inline]
    pub(crate) fn match_mask(&self, head_slice: u32, count: usize, rem_mask: u32) -> u32 {
        use core::arch::x86_64::{
            __m128i, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_load_si128, _mm_movemask_ps,
            _mm_set1_epi32,
        };

        #[inline(always)]
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "AlignedHeads is 64-byte aligned, which exceeds __m128i's 16-byte alignment"
        )]
        unsafe fn eq_chunk16(base: *const u32, tgt: __m128i) -> u32 {
            let p = base.cast::<__m128i>();
            // SAFETY: Caller guarantees `base` is 16-byte aligned with 16 readable `u32` lanes.
            unsafe {
                let mut mask = 0u32;
                for idx in 0..4usize {
                    let cmp = _mm_cmpeq_epi32(_mm_load_si128(p.add(idx)), tgt);
                    let m = _mm_movemask_ps(_mm_castsi128_ps(cmp)).cast_unsigned();
                    mask |= m << (idx * 4);
                }
                mask
            }
        }

        // SAFETY: `self.heads` borrows a live 64-byte-aligned `[u32; 32]`; SSE2 is baseline on `x86_64`.
        unsafe {
            let base = self.heads.0.as_ptr();
            let tgt = _mm_set1_epi32(head_slice.cast_signed());
            let mut mask = eq_chunk16(base, tgt);
            if count > 16 {
                mask |= eq_chunk16(base.add(16), tgt) << 16;
            }
            mask & rem_mask
        }
    }
}

/// Two 16-lane portable SIMD vectors holding up to 32 slab head-slice indices for batch matching.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) struct HeadVec<'a> {
    lo: core::simd::Simd<u32, 16>,
    hi: core::simd::Simd<u32, 16>,
    _marker: core::marker::PhantomData<&'a AlignedHeads>,
}

#[cfg(not(target_arch = "x86_64"))]
impl<'a> HeadVec<'a> {
    #[inline]
    pub(crate) fn load(heads: &'a AlignedHeads) -> Self {
        use core::simd::Simd;
        // `AlignedHeads` is prefilled with `u32::MAX` and `match_mask` masks by `rem_mask`, so
        // loading the upper 16 lanes unconditionally avoids a blend on `aarch64`.
        let lo = Simd::from_slice(&heads.0[..16]);
        let hi = Simd::from_slice(&heads.0[16..32]);
        Self { lo, hi, _marker: core::marker::PhantomData }
    }

    #[inline]
    pub(crate) fn match_mask(&self, head_slice: u32, count: usize, rem_mask: u32) -> u32 {
        use core::simd::Simd;
        use core::simd::cmp::SimdPartialEq;
        let target = Simd::splat(head_slice);
        let m_lo = self.lo.simd_eq(target).to_bitmask() as u32;
        let m_hi = if count > 16 { (self.hi.simd_eq(target).to_bitmask() as u32) << 16 } else { 0 };
        (m_lo | m_hi) & rem_mask
    }
}

/// Prefetches the next slab descriptor (and its external bitmap when `nw > 2`).
///
/// Lowers to `prfm pstl1keep` (write-intent) on `aarch64` and `prefetcht0` on baseline `x86-64`.
#[inline]
pub(crate) fn prefetch_slab_write(
    all_slabs: *mut Slab,
    all_bitmaps: *mut AtomicU64,
    next_head: usize,
    nw: u8,
) {
    prefetch_write(all_slabs.wrapping_add(next_head), Locality::L1);
    if nw > 2 {
        prefetch_write(all_bitmaps.wrapping_add(next_head * BITMAP_WORDS_PER_SLICE), Locality::L1);
    }
}
