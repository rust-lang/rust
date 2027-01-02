//! The functions for u16 and u32 use the [Karatsuba square root algorithm][1] to compute the
//! [integer square root](https://en.wikipedia.org/wiki/Integer_square_root)
//! for the primitive integer types.
//! For u64 and u128 we use Newton's method to approximate 1/sqrt(n), and perform a final
//! [Karp-Markstein step][2] to get exactness (see also [Brent and Zimmermann][3]). This is
//! faster for the larger cases as it trades divisions for multiplications.
//!
//! The signed integer functions can only handle **nonnegative** inputs, so
//! that must be checked before calling those.
//!
//! [1]: <https://web.archive.org/web/20230511212802/https://inria.hal.science/inria-00072854v1/file/RR-3805.pdf>
//! "Paul Zimmermann. Karatsuba Square Root. \[Research Report\] RR-3805,
//! INRIA. 1999, pp.8. (inria-00072854)"
//!
//! [2]: <https://doi.org/10.1145/279232.279237>
//! "Alan H. Karp and Peter Markstein. High-Precision Division and Square Root.
//! ACM Transactions on Mathematical Software, 23(4), 1997, pp. 561-589."
//!
//! [3]: <https://arxiv.org/abs/1004.4710>
//! "Richard P. Brent and Paul Zimmermann. Modern Computer Arithmetic.
//! Cambridge Monographs on Applied and Computational Mathematics 18,
//! Cambridge University Press. 2010. (doi:10.1017/CBO9780511921698)"
//!
/// This array stores the [integer square roots](
/// https://en.wikipedia.org/wiki/Integer_square_root) and remainders of each
/// [`u8`](prim@u8) value. For example, `U8_ISQRT_WITH_REMAINDER[17]` will be
/// `(4, 1)` because the integer square root of 17 is 4 and because 17 is 1
/// higher than 4 squared.
const U8_ISQRT_WITH_REMAINDER: [(u8, u8); 256] = {
    let mut result = [(0, 0); 256];

    let mut n: usize = 0;
    let mut isqrt_n: usize = 0;
    while n < result.len() {
        result[n] = (isqrt_n as u8, (n - isqrt_n.pow(2)) as u8);

        n += 1;
        if n == (isqrt_n + 1).pow(2) {
            isqrt_n += 1;
        }
    }

    result
};

/// Returns the [integer square root](
/// https://en.wikipedia.org/wiki/Integer_square_root) of any [`u8`](prim@u8)
/// input.
#[must_use = "this returns the result of the operation, \
              without modifying the original"]
#[inline]
pub(in crate::num) const fn u8(n: u8) -> u8 {
    U8_ISQRT_WITH_REMAINDER[n as usize].0
}

/// Generates a `u*` function that returns the [integer square root](
/// https://en.wikipedia.org/wiki/Integer_square_root) of any input of
/// a specific unsigned integer type.
macro_rules! unsigned_fn {
    ($UnsignedT:ident, $HalfBitsT:ident, $stages:ident) => {
        /// Returns the [integer square root](
        /// https://en.wikipedia.org/wiki/Integer_square_root) of any
        #[doc = concat!("[`", stringify!($UnsignedT), "`](prim@", stringify!($UnsignedT), ")")]
        /// input.
        #[must_use = "this returns the result of the operation, \
                      without modifying the original"]
        #[inline]
        pub(in crate::num) const fn $UnsignedT(mut n: $UnsignedT) -> $UnsignedT {
            if n <= <$HalfBitsT>::MAX as $UnsignedT {
                $HalfBitsT(n as $HalfBitsT) as $UnsignedT
            } else {
                // The normalization shift satisfies the Karatsuba square root
                // algorithm precondition "a₃ ≥ b/4" where a₃ is the most
                // significant quarter of `n`'s bits and b is the number of
                // values that can be represented by that quarter of the bits.
                //
                // b/4 would then be all 0s except the second most significant
                // bit (010...0) in binary. Since a₃ must be at least b/4, a₃'s
                // most significant bit or its neighbor must be a 1. Since a₃'s
                // most significant bits are `n`'s most significant bits, the
                // same applies to `n`.
                //
                // The reason to shift by an even number of bits is because an
                // even number of bits produces the square root shifted to the
                // left by half of the normalization shift:
                //
                // sqrt(n << (2 * p))
                // sqrt(2.pow(2 * p) * n)
                // sqrt(2.pow(2 * p)) * sqrt(n)
                // 2.pow(p) * sqrt(n)
                // sqrt(n) << p
                //
                // Shifting by an odd number of bits leaves an ugly sqrt(2)
                // multiplied in:
                //
                // sqrt(n << (2 * p + 1))
                // sqrt(2.pow(2 * p + 1) * n)
                // sqrt(2 * 2.pow(2 * p) * n)
                // sqrt(2) * sqrt(2.pow(2 * p)) * sqrt(n)
                // sqrt(2) * 2.pow(p) * sqrt(n)
                // sqrt(2) * (sqrt(n) << p)
                const EVEN_MAKING_BITMASK: u32 = !1;
                let normalization_shift = n.leading_zeros() & EVEN_MAKING_BITMASK;
                n <<= normalization_shift;

                let s = $stages(n);

                let denormalization_shift = normalization_shift >> 1;
                s >> denormalization_shift
            }
        }
    };
}

/// Generates the first stage of the computation after normalization.
///
/// # Safety
///
/// `$n` must be nonzero.
macro_rules! first_stage {
    ($original_bits:literal, $n:ident) => {{
        debug_assert!($n != 0, "`$n` is  zero in `first_stage!`.");

        const N_SHIFT: u32 = $original_bits - 8;
        let n = $n >> N_SHIFT;

        let (s, r) = U8_ISQRT_WITH_REMAINDER[n as usize];

        // Inform the optimizer that `s` is nonzero. This will allow it to
        // avoid generating code to handle division-by-zero panics in the next
        // stage.
        //
        // SAFETY: If the original `$n` is zero, the top of the `unsigned_fn`
        // macro recurses instead of continuing to this point, so the original
        // `$n` wasn't a 0 if we've reached here.
        //
        // Then the `unsigned_fn` macro normalizes `$n` so that at least one of
        // its two most-significant bits is a 1.
        //
        // Then this stage puts the eight most-significant bits of `$n` into
        // `n`. This means that `n` here has at least one 1 bit in its two
        // most-significant bits, making `n` nonzero.
        //
        // `U8_ISQRT_WITH_REMAINDER[n as usize]` will give a nonzero `s` when
        // given a nonzero `n`.
        unsafe { crate::hint::assert_unchecked(s != 0) };
        (s, r)
    }};
}

/// Generates a middle stage of the computation.
///
/// # Safety
///
/// `$s` must be nonzero.
macro_rules! middle_stage {
    ($original_bits:literal, $ty:ty, $n:ident, $s:ident, $r:ident) => {{
        debug_assert!($s != 0, "`$s` is  zero in `middle_stage!`.");

        const N_SHIFT: u32 = $original_bits - <$ty>::BITS;
        let n = ($n >> N_SHIFT) as $ty;

        const HALF_BITS: u32 = <$ty>::BITS >> 1;
        const QUARTER_BITS: u32 = <$ty>::BITS >> 2;
        const LOWER_HALF_1_BITS: $ty = (1 << HALF_BITS) - 1;
        const LOWEST_QUARTER_1_BITS: $ty = (1 << QUARTER_BITS) - 1;

        let lo = n & LOWER_HALF_1_BITS;
        let numerator = (($r as $ty) << QUARTER_BITS) | (lo >> QUARTER_BITS);
        let denominator = ($s as $ty) << 1;
        let q = numerator / denominator;
        let u = numerator % denominator;

        let mut s = ($s << QUARTER_BITS) as $ty + q;
        let (mut r, overflow) =
            ((u << QUARTER_BITS) | (lo & LOWEST_QUARTER_1_BITS)).overflowing_sub(q * q);
        if overflow {
            r = r.wrapping_add(2 * s - 1);
            s -= 1;
        }

        // Inform the optimizer that `s` is nonzero. This will allow it to
        // avoid generating code to handle division-by-zero panics in the next
        // stage.
        //
        // SAFETY: If the original `$n` is zero, the top of the `unsigned_fn`
        // macro recurses instead of continuing to this point, so the original
        // `$n` wasn't a 0 if we've reached here.
        //
        // Then the `unsigned_fn` macro normalizes `$n` so that at least one of
        // its two most-significant bits is a 1.
        //
        // Then these stages take as many of the most-significant bits of `$n`
        // as will fit in this stage's type. For example, the stage that
        // handles `u32` deals with the 32 most-significant bits of `$n`. This
        // means that each stage has at least one 1 bit in `n`'s two
        // most-significant bits, making `n` nonzero.
        //
        // Then this stage will produce the correct integer square root for
        // that `n` value. Since `n` is nonzero, `s` will also be nonzero.
        unsafe { crate::hint::assert_unchecked(s != 0) };
        (s, r)
    }};
}

/// Generates the last stage of the computation before denormalization.
///
/// # Safety
///
/// `$s` must be nonzero.
macro_rules! last_stage {
    ($ty:ty, $n:ident, $s:ident, $r:ident) => {{
        debug_assert!($s != 0, "`$s` is  zero in `last_stage!`.");

        const HALF_BITS: u32 = <$ty>::BITS >> 1;
        const QUARTER_BITS: u32 = <$ty>::BITS >> 2;
        const LOWER_HALF_1_BITS: $ty = (1 << HALF_BITS) - 1;

        let lo = $n & LOWER_HALF_1_BITS;
        let numerator = (($r as $ty) << QUARTER_BITS) | (lo >> QUARTER_BITS);
        let denominator = ($s as $ty) << 1;

        let q = numerator / denominator;
        let mut s = ($s << QUARTER_BITS) as $ty + q;
        let (s_squared, overflow) = s.overflowing_mul(s);
        if overflow || s_squared > $n {
            s -= 1;
        }
        s
    }};
}

/// Takes the normalized [`u16`](prim@u16) input and gets its normalized
/// [integer square root](https://en.wikipedia.org/wiki/Integer_square_root).
///
/// # Safety
///
/// `n` must be nonzero.
#[inline]
const fn u16_stages(n: u16) -> u16 {
    let (s, r) = first_stage!(16, n);
    last_stage!(u16, n, s, r)
}

/// Takes the normalized [`u32`](prim@u32) input and gets its normalized
/// [integer square root](https://en.wikipedia.org/wiki/Integer_square_root).
///
/// # Safety
///
/// `n` must be nonzero.
#[inline]
const fn u32_stages(n: u32) -> u32 {
    let (s, r) = first_stage!(32, n);
    let (s, r) = middle_stage!(32, u16, n, s, r);
    last_stage!(u32, n, s, r)
}

unsigned_fn!(u16, u8, u16_stages);
unsigned_fn!(u32, u16, u32_stages);

/// Instantiate this panic logic once, rather than for all the isqrt methods
/// on every single primitive type.
#[cold]
#[track_caller]
pub(in crate::num) const fn panic_for_negative_argument() -> ! {
    panic!("argument of integer square root cannot be negative")
}

// Integer square roots for u64 and u128.
//
// # Overview
//
// 1. Normalize: shift n left by an even amount so x = n*4^k fills its type.
//    Then floor(sqrt(n)) = floor(sqrt(x)) >> k.
// 2. Seed: y ~ 1/sqrt(a) from a table indexed by the leading bits of a.
// 3. Newton steps on 1/sqrt: in u32 while ~30 bits suffice, in u64 after that.
// 4. Karp-Markstein: s = a*y, then s + y*(x - s^2)/2 gives sqrt(x) to within
//    one; one bounded correction (at most one step either way) makes it exact.
//
// # Notation
//
// - N: bits of the type (64 or 128).
// - x: the normalized input, x in [2^(N-2), 2^N).
// - a: the top N/2 bits of x as a fraction, a = floor(x / 2^(N/2)) / 2^(N/2),
//   so a in [1/4, 1). For u128 the u32 step uses only the top 32 bits of a.
// - r = 1/sqrt(a), the exact value, r in (1, 2].
// - y: the running approximation of r.
// - s: the approximation of sqrt(x) that Karp-Markstein starts from.
// - Qf: a value stored as an integer v means v / 2^f. The seed is Q15; in u32
//   steps y is Q30 and a is Q32; in u64 steps y is Q62 and a is Q64.
// - e_k: relative error of y after k Newton steps, y = r(1 + e_k); e_0 is the
//   seed's. b_k = -log2|e_k| is the same thing in bits.
// - e_s: relative error of s, s = sqrt(x)(1 + e_s).
// - E: at the start of step 4, a bound on |e_s| and on the relative error of y
//   as an estimate of 2^(N/2)/sqrt(x) (that is, e_k plus the truncation of a).
// - M = 1.5 E^2 (1 + E) sqrt(x): how far Karp-Markstein in exact arithmetic
//   can fall below sqrt(x). m: how far it can land above; tiny.
// - t < 2^-15: the extra error of Karp-Markstein from residual bits dropped.
//
// # Error analysis
//
// All errors are two-sided: the table rounds to nearest, and truncating y^2
// inside a Newton step pushes y up while the other truncations push it down.
//
// ## Seed
//
// |e_0| <= 2^-9. Entry k is used for a in [k/2^9, (k+1)/2^9), and
// 1 + e_0 = T[k] sqrt(a) / 2^15 is increasing in a, so the interval ends are
// the worst case. A const assert below checks both ends of every entry, Q15
// rounding included.
//
// ## Newton, exact arithmetic
//
// r(1 + e) -> r(1 - 1.5 e^2 - 0.5 e^3), so |e_(k+1)| <= 1.5 e_k^2 (1 + |e_k|/3).
// In bits: b_(k+1) = 2 b_k - 0.585, so b_k = 2^k (b_0 - 0.585) + 0.585
// (`newton_steps_needed`).
//
// ## Newton, truncation
//
// Let u = 2^-30 for a u32 step and u = 2^-62 for a u64 step: the weight of the
// last bit of y. All three truncations are floors. With a < 1 and y < 2 (the
// y < 2 lemma):
// - y_sq = floor(y^2): residual = 3 - a*y_sq grows by < a*u, so y goes up by
//   < y*a*u/2 < u. This is the only upward push.
// - residual = floor(...): y goes down by < y*u/2 < u.
// - y*residual/2, floored: y goes down by < u.
// Relative to y > 1 each step therefore adds d in (-2u, +u): (-2^-29, +2^-30)
// for a u32 step, (-2^-61, +2^-62) for a u64 step.
//
// ## Truncating a and s
//
// Taking a from the leading B bits of x, and truncating s, each add
// < 2^-(B-2) relative (B = 32 or 64 for a, N/2 for s). Both enter E.
//
// ## Karp-Markstein, exact arithmetic
//
// With s = sqrt(x)(1 + e_s) and y read as (1 + e)/sqrt(x),
//   s + y(x - s^2)/2 = sqrt(x) (1 - e_s^2/2 - e_s e - e_s^2 e/2).
// So the error is in [-M, +m], with m <= |e_s - e| |e| sqrt(x) (positive only
// if e_s and e differ in sign).
//
// ## Karp-Markstein, truncation
//
// The correction is truncated when added and rounded up (truncated + 1) when
// subtracted, so the computed result is in (exact - 1 - t, exact + t).
//
// ## Final correction
//
// root - sqrt(x) is in (-1 - t - M, t + m). If M + t < 1, root lies in
// [floor(sqrt(x)) - 1, floor(sqrt(x)) + 1], and `correct_once_*` moves it at
// most one step either way.
//
// # Precision table
//
// M <= 1/2 needs 1.5 E^2 2^(N/2) <= 1/2, i.e. b >= (N/2 + 1.585)/2
// (`km_required_bits_x100`). Bits of E per type:
//
//   type  needs  seed  steps  reached                          M
//   u64   16.8   9.0   1      17.4                             2^-2.25 = 0.21
//   u128  32.8   9.0   2      34.2 (u32 step, then u64 step)   2^-3.9 = 0.067
//
// Margin: the hard limit M + t < 1 is 32.3 bits for u128, so about 2 bits of
// margin in E and 3.9 bits in M. For u64 the margin is about 1.1 bits in E
// (17.4 against the limit of 16.3).
//
// # The y < 2 lemma
//
// Every Newton step returns y < 2 (in Q30: < 2^31; in Q62: < 2^63). This is
// what keeps y_sq < 4 in the Newton steps and the products in `u64` and `u128`
// within their types. The error analysis alone does not give it: r = 2 at
// a = 1/4 and the error is two-sided, so it allows y slightly above 2.
//
// u32 step (the one step of `u64`, the same one `rsqrt_q62` starts with): a
// takes values in [2^30, 2^32) in Q32, and an exhaustive test runs that step
// on every one of them (see "What's checked where").
//
// u64 step (the second step of `rsqrt_q62`). Write a = a_int / 2^64 with
// a_int >= 2^62, and y_2 for the result.
//
// A. The u64 step overshoots r by less than 2^-62. Its input y = r(1 + e_1)
//    is exact (a Q30 value shifted left). In exact arithmetic the step gives
//    r(1 - 1.5 e_1^2 - 0.5 e_1^3) = r(1 - e_1^2 (1.5 + 0.5 e_1)) <= r for
//    every e_1 >= -3, whatever its sign. Of the three floors (see "Newton,
//    truncation") only y_sq pushes up: residual grows by < a*2^-62, so the
//    result grows by < y*a*2^-63. Hence
//    y_2 < r(1 - e_1^2 (1.5 + 0.5 e_1)) + y*a*2^-63 <= r + 2^-62,
//    since y*a = sqrt(a)(1 + e_1) < 2 (a < 1, |e_1| < 2^-17 after the u32 step).
// B. a_int >= 2^62 + 2, i.e. a >= 1/4 + 2^-63. r is decreasing in a, so
//    r <= 1/sqrt(1/4 + 2^-63) = 2/sqrt(1 + u) with u = 2^-61. For u >= 0,
//    1/sqrt(1 + u) <= 1 - u/2 + 3u^2/8 (the next Taylor term is negative), so
//    r <= 2 - 2^-61 + 3*2^-124, and by A
//    y_2 < r + 2^-62 <= 2 - 2^-62 + 3*2^-124 < 2.
// C. a_int in {2^62, 2^62 + 1}. Both read table entry 128, which is exactly
//    65408 / 2^15 = 2 - 2^-8 (const assert), so e_0 = -2^-9 (to within 2^-63).
//    The u32 step leaves e_1 = -1.5*2^-18 + 2^-28 ~ -2^-17.4, up to its
//    truncation (< 2^-29) and a cut to 32 bits (< 2^-31); the u64 step then
//    puts y_2 about 2^-33.25 below r, far more than the 2^-62 of A. Both
//    values are also checked directly by const asserts after `rsqrt_q62`.
//
// B and C together cover every a_int >= 2^62.
//
// # What's checked where
//
// - Const asserts (every build): the seed bound for every table entry; entry
//   128 = 65408 and both values of case C; the step counts and the "needs"
//   column of the precision table.
// - Tests (coretests, `num::int_sqrt`):
//   - root^2 <= n < (root + 1)^2 near every power of two, at perfect squares
//     and their neighbours, at the type limits, and at both ends of every
//     seed-table interval;
//   - `rsqrt_q62_seed_interval_ends`: `rsqrt_q62` at both ends of every table
//     interval stays below 2 and reaches the u128 row's 34.2 bits (34.247; the
//     worst case is a = 2^62);
//   - `newton_u32_exhaustive`, #[ignore]d (run with --ignored, release build):
//     the u32 step on every a in [2^30, 2^32) stays below 2 and reaches
//     the u64 row's 17.4 bits.
//

/// Leading bits of `a` used to index the seed table.
///
/// Public for tests only.
pub const TABLE_BITS: u32 = 9;
/// a in [1/4, 1) means the top two of those bits are 01, 10 or 11: skip the 00 quarter.
///
/// Public for tests only.
pub const TABLE_OFFSET: usize = 1 << (TABLE_BITS - 2);
const TABLE_LEN: usize = (1 << TABLE_BITS) - TABLE_OFFSET;

const RSQRT_TABLE: [u16; TABLE_LEN] = build_rsqrt_table();

/// Worst seed error: 2^-9, i.e. 9.0 bits (see "Seed"). Times 100.
const SEED_BITS_X100: u64 = 900;

/// Newton steps in `u64`, all in u32 (see the precision table).
///
/// Public for tests only.
pub const U64_STEPS: u32 = newton_steps_needed(SEED_BITS_X100, km_required_bits_x100(32));
const U128_STEPS: u32 = newton_steps_needed(SEED_BITS_X100, km_required_bits_x100(64));

// Precision table: the "needs" and "steps" columns.
const _: () = assert!(km_required_bits_x100(32) == 1679);
const _: () = assert!(km_required_bits_x100(64) == 3279);
const _: () = assert!(U64_STEPS == 1);
const _: () = assert!(U128_STEPS == 2);

// Seed: |e_0| <= 2^-9 at both ends of every entry.
const _: () = assert!(seed_error_within_2_pow_minus_9());
// Case C of the y < 2 lemma: entry 128 is exactly 2 - 2^-8.
const _: () = assert!(RSQRT_TABLE[128 - TABLE_OFFSET] == 65408);

/// y ~ 1/sqrt(a) in Q62 for a in [2^62, 2^64) read as Q64: one u32 step, then one u64 step.
///
/// Public for tests only.
#[inline]
pub const fn rsqrt_q62(a: u64) -> u64 {
    let a_high = (a >> 32) as u32; // Q32
    let y = newton_step_u32(rsqrt_seed(a_high) << (30 - 15), a_high); // Q30
    newton_step_u64((y as u64) << 32, a) // Q62
}

// Case C of the y < 2 lemma: the only two a_int not covered by case B.
const _: () = assert!(rsqrt_q62(1 << 62) < 2 << 62);
const _: () = assert!(rsqrt_q62((1 << 62) + 1) < 2 << 62);

/// floor(sqrt(n)) for u64.
#[inline]
pub(in crate::num) const fn u64(n: u64) -> u64 {
    if n <= u32::MAX as u64 {
        return u32(n as u32) as u64;
    }
    let shift = n.leading_zeros() & !1;
    let x = n << shift; // [2^62, 2^64)
    let a = (x >> 32) as u32; // Q32

    let mut y = rsqrt_seed(a) << (30 - 15); // Q30
    let mut step = 0;
    while step < U64_STEPS {
        y = newton_step_u32(y, a);
        step += 1;
    }

    // sqrt(x) = a*y / 2^30, 1/(2 sqrt(x)) = y / 2^63.
    // |s - sqrt(x)| < 2^-17.41 * 2^32 + 1 < 2^14.6 (17.41 bits, u64 row), so
    // residual < 2^14.6 * 2^33.1 = 2^47.7; dropping 16 bits leaves < 2^31.7,
    // times y < 2^31 (y < 2 lemma): < 2^62.7 in a u64.
    let y = y as u64;
    let s = at_most((a as u64 * y) >> 30, u32::MAX as u64);
    let root = karp_markstein_u64(x, s, y, 16, 63);
    correct_once_u64(root, x) >> (shift / 2)
}

/// floor(sqrt(n)) for u128.
#[inline]
pub(in crate::num) const fn u128(n: u128) -> u128 {
    if n <= u64::MAX as u128 {
        return u64(n as u64) as u128;
    }
    let shift = n.leading_zeros() & !1;
    let x = n << shift; // [2^126, 2^128)
    let a = (x >> 64) as u64; // Q64
    let y = rsqrt_q62(a);

    // sqrt(x) = a*y / 2^62, 1/(2 sqrt(x)) = y / 2^127.
    // |s - sqrt(x)| < 2^-34.2 * 2^64 + 1 < 2^29.9 (34.2 bits, u128 row), so
    // residual < 2^29.9 * 2^65.1 = 2^95; dropping 40 bits leaves < 2^55, times
    // y < 2^63 (y < 2 lemma): < 2^118 in a u128.
    let s_wide = mul_u64(a, y) >> 62; // can exceed u64::MAX by a hair for x near 2^128
    let s = if s_wide > u64::MAX as u128 { u64::MAX } else { s_wide as u64 };
    let root = karp_markstein_u128(x, s, y, 40, 127);
    (correct_once_u128(root, x) >> (shift / 2)) as u128
}

/// Newton steps from `seed_bits` to `target_bits`, exact-arithmetic:
/// b_k = 2^k (seed - 0.585) + 0.585 (log2 1.5 ~ 0.585). Times 100 to stay float-free.
#[inline]
const fn newton_steps_needed(seed_bits_x100: u64, target_bits_x100: u64) -> u32 {
    let mut steps = 0;
    while ((seed_bits_x100 - 58) << steps) + 58 < target_bits_x100 {
        steps += 1;
    }
    steps
}

/// Bits of y needed before Karp-Markstein for a `result_bits` result:
/// (result_bits + 1.585)/2 keeps M <= 1/2. Times 100.
#[inline]
const fn km_required_bits_x100(result_bits: u64) -> u64 {
    (100 * result_bits + 158 + 1) / 2
}

/// Seed y ~ 1/sqrt(a) in Q15, for a in [2^30, 2^32) read as Q32.
///
/// Public for tests only.
#[inline]
pub const fn rsqrt_seed(a: u32) -> u32 {
    let index = (a >> (32 - TABLE_BITS)) as usize - TABLE_OFFSET;
    RSQRT_TABLE[index] as u32
}

/// y <- y*(3 - a*y^2)/2, with y in Q30 and a in Q32.
///
/// Public for tests only.
#[inline]
pub const fn newton_step_u32(y: u32, a: u32) -> u32 {
    let y_sq = ((y as u64 * y as u64) >> 30) as u32; // Q30, < 4
    let a_y_sq = a as u64 * y_sq as u64; // Q62, ~ 1
    let residual = ((3u64 << 62) - a_y_sq) >> 32; // Q30, 3 - a*y^2 ~ 2
    ((y as u64 * residual) >> 31) as u32 // Q30, y*residual/2
}

/// y <- y*(3 - a*y^2)/2, with y in Q62 and a in Q64.
#[inline]
const fn newton_step_u64(y: u64, a: u64) -> u64 {
    let y_sq = (mul_u64(y, y) >> 62) as u64; // Q62, < 4
    let a_y_sq = mul_u64(a, y_sq); // Q126, ~ 1
    let residual = ((3u128 << 126) - a_y_sq) >> 64; // Q62, 3 - a*y^2 ~ 2
    (mul_u64(y, residual as u64) >> 63) as u64 // Q62, y*residual/2
}

/// s +- (|x - s^2| >> drop) * y >> (shift - drop), where 1/(2 sqrt(x)) = y / 2^shift.
/// Truncated when added, truncated + 1 when subtracted (see "Karp-Markstein, truncation").
#[inline]
const fn karp_markstein_u64(x: u64, s: u64, y: u64, drop: u32, shift: u32) -> u64 {
    let s_sq = s * s;
    if s_sq <= x {
        s + ((((x - s_sq) >> drop) * y) >> (shift - drop))
    } else {
        s - ((((s_sq - x) >> drop) * y) >> (shift - drop)) - 1
    }
}

/// As `karp_markstein_u64`, for x up to 2^128 and s, y up to 2^64.
#[inline]
const fn karp_markstein_u128(x: u128, s: u64, y: u64, drop: u32, shift: u32) -> u64 {
    let s_sq = mul_u64(s, s);
    if s_sq <= x {
        let correction = mul_u64(((x - s_sq) >> drop) as u64, y) >> (shift - drop);
        s.saturating_add(correction as u64)
    } else {
        let correction = mul_u64(((s_sq - x) >> drop) as u64, y) >> (shift - drop);
        s - correction as u64 - 1
    }
}

/// From [floor(sqrt(x)) - 1, floor(sqrt(x)) + 1] to floor(sqrt(x)).
#[inline]
const fn correct_once_u64(root: u64, x: u64) -> u64 {
    if square_exceeds_u64(root, x) {
        root - 1
    } else if square_exceeds_u64(root + 1, x) {
        root
    } else {
        root + 1
    }
}

#[inline]
const fn correct_once_u128(root: u64, x: u128) -> u64 {
    if mul_u64(root, root) > x {
        root - 1
    } else if root == u64::MAX || mul_u64(root + 1, root + 1) > x {
        root
    } else {
        root + 1
    }
}

#[inline]
const fn square_exceeds_u64(r: u64, x: u64) -> bool {
    match r.checked_mul(r) {
        Some(square) => square > x,
        None => true,
    }
}

#[inline]
const fn at_most(value: u64, max: u64) -> u64 {
    if value > max { max } else { value }
}

#[inline]
const fn mul_u64(a: u64, b: u64) -> u128 {
    a as u128 * b as u128
}

/// Entry k covers a in [k/2^TABLE_BITS, (k+1)/2^TABLE_BITS) and holds the
/// minimax constant 2/(sqrt(lo) + sqrt(hi)) = 2*sqrt(2^TABLE_BITS)/(sqrt(k) + sqrt(k+1)), in Q15.
/// Built with integer square roots scaled by 2^20, so no floats even here.
const fn build_rsqrt_table() -> [u16; TABLE_LEN] {
    const ROOT_SCALE: u32 = 20;
    let sqrt_full = isqrt_bitwise((1 << TABLE_BITS) << (2 * ROOT_SCALE));
    let mut table = [0u16; TABLE_LEN];
    let mut i = 0;
    while i < TABLE_LEN {
        let k = (i + TABLE_OFFSET) as u64;
        let denominator =
            isqrt_bitwise(k << (2 * ROOT_SCALE)) + isqrt_bitwise((k + 1) << (2 * ROOT_SCALE));
        table[i] = (((sqrt_full << 16) + denominator / 2) / denominator) as u16;
        i += 1;
    }
    table
}

/// |e_0| <= 2^-9 for every entry, in exact integer arithmetic; compile time only.
/// With T = RSQRT_TABLE[k - TABLE_OFFSET] and a in [k, k+1] / 2^TABLE_BITS,
/// 1 - 2^-9 <= T sqrt(a) / 2^15 <= 1 + 2^-9 at both ends, squared:
/// T^2 k >= 2^TABLE_BITS (2^15 - 2^6)^2 and T^2 (k+1) <= 2^TABLE_BITS (2^15 + 2^6)^2.
const fn seed_error_within_2_pow_minus_9() -> bool {
    let low = (1u64 << TABLE_BITS) * ((1 << 15) - (1 << 6)) * ((1 << 15) - (1 << 6));
    let high = (1u64 << TABLE_BITS) * ((1 << 15) + (1 << 6)) * ((1 << 15) + (1 << 6));
    let mut i = 0;
    while i < TABLE_LEN {
        let k = (i + TABLE_OFFSET) as u64;
        let t_sq = RSQRT_TABLE[i] as u64 * RSQRT_TABLE[i] as u64;
        if t_sq * k < low || t_sq * (k + 1) > high {
            return false;
        }
        i += 1;
    }
    true
}

/// Digit-by-digit integer square root; compile time only (table construction).
const fn isqrt_bitwise(v: u64) -> u64 {
    let mut remainder = v;
    let mut root = 0;
    let mut bit = 1u64 << 62;
    while bit > v {
        bit >>= 2;
    }
    while bit != 0 {
        if remainder >= root + bit {
            remainder -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}
