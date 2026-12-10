//! The 16-bit brain floating-point type.

#![unstable(feature = "f16b", issue = "160630")]

use crate::{fmt, mem};

/// A 16-bit brain floating-point value.
///
/// This type stores values using the bfloat16 encoding. It deliberately
/// exposes only raw-bit construction, comparison, formatting, and lossless
/// widening to [`f32`].
///
/// The 16-bit brain floating-point intends to preserve the dynamic range of
/// a 32-bit floating-point value while using half the storage. It does
/// this by using 8 bits for the exponent, the same as `f32`, but only
/// using 7 bits for the mantissa. See [Wikipedia on bfloat16][wikipedia] for
/// more information.
///
/// [wikipedia]: https://en.wikipedia.org/wiki/Bfloat16_floating-point_format
#[lang = "f16b"]
#[doc(alias = "bf16")] // what hardware often names it
#[doc(alias = "bfloat")] // LLVM's name
#[doc(alias = "bfloat16")] // Wikipedia's name
#[doc(alias = "bfloat16_t")] // The C++ `stdfloat` name
#[allow(non_camel_case_types)]
#[repr(transparent)]
#[unstable(feature = "f16b", issue = "160630")]
pub struct f16b(u16);

#[doc(test(attr(
    feature(cfg_target_has_reliable_f16b),
    allow(internal_features, unused_features)
)))]
impl f16b {
    /// The size of this float type in bits.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const BITS: u32 = 16;

    /// The radix or base of the internal representation of `f64`.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const RADIX: u32 = 2;

    /// One greater than the maximum possible power of 2 exponent
    /// for a significand bounded by 1 ≤ x < 2 (i.e. the IEEE definition).
    ///
    /// This corresponds to the exact maximum possible power of 2 exponent
    /// for a significand bounded by 0.5 ≤ x < 1 (i.e. the C definition).
    /// In other words, all numbers representable by this type are
    /// strictly less than 2<sup><i>MAX_EXP</i></sup>.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MAX_EXP: i32 = 128;

    /// One greater than the minimum possible *normal* power of 2 exponent
    /// for a significand bounded by 1 ≤ x < 2 (i.e. the IEEE definition).
    ///
    /// This corresponds to the exact minimum possible *normal* power of 2 exponent
    /// for a significand bounded by 0.5 ≤ x < 1 (i.e. the C definition).
    /// In other words, all normal numbers representable by this type are
    /// greater than or equal to 0.5&nbsp;×&nbsp;2<sup><i>MIN_EXP</i></sup>.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MIN_EXP: i32 = -125;

    /// Minimum <i>x</i> for which 10<sup><i>x</i></sup> is normal.
    ///
    /// Equal to ceil(log<sub>10</sub>&nbsp;[`MIN_POSITIVE`]).
    ///
    /// [`MIN_POSITIVE`]: f32::MIN_POSITIVE
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MIN_10_EXP: i32 = -37;

    /// Maximum <i>x</i> for which 10<sup><i>x</i></sup> is normal.
    ///
    /// Equal to floor(log<sub>10</sub>&nbsp;[`MAX`]).
    ///
    /// [`MAX`]: f32::MAX
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MAX_10_EXP: i32 = 38;

    /// Number of significant digits in base 2.
    ///
    /// Note that the size of the mantissa in the bitwise representation is one
    /// smaller than this since the leading 1 is not stored explicitly.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MANTISSA_DIGITS: i32 = 7;

    /// Smallest finite `f16b` value.
    ///
    /// Equal to &minus;[`MAX`].
    ///
    /// [`MAX`]: f16b::MAX
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MIN: f16b = f16b::from_bits(0x0080);

    /// Largest finite `f16b` value.
    ///
    /// Equal to
    /// (1&nbsp;&minus;&nbsp;2<sup>&minus;[`MANTISSA_DIGITS`]</sup>)&nbsp;2<sup>[`MAX_EXP`]</sup>.
    ///
    /// [`MANTISSA_DIGITS`]: f16b::MANTISSA_DIGITS
    /// [`MAX_EXP`]: f16b::MAX_EXP
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MAX: f16b = f16b::from_bits(0x7f7f);

    /// [Machine epsilon] value for `f16b`.
    ///
    /// This is the difference between `1.0` and the next larger representable number.
    ///
    /// Equal to 2<sup>1&nbsp;&minus;&nbsp;[`MANTISSA_DIGITS`]</sup>.
    ///
    /// [Machine epsilon]: https://en.wikipedia.org/wiki/Machine_epsilon
    /// [`MANTISSA_DIGITS`]: f16b::MANTISSA_DIGITS
    #[unstable(feature = "f16b", issue = "160630")]
    pub const EPSILON: u16 = 0x3c00;

    /// Infinity (∞).
    #[unstable(feature = "f16b", issue = "160630")]
    pub const INFINITY: f16b = f16b::from_bits(0x7f80);

    /// Negative Infinity (-∞).
    #[unstable(feature = "f16b", issue = "160630")]
    pub const NEG_INFINITY: f16b = f16b::from_bits(0xff80);

    /// Not a Number (NaN).
    ///
    /// Note that IEEE 754 doesn't define just a single NaN value; a plethora of bit patterns are
    /// considered to be NaN. Furthermore, the standard makes a difference between a "signaling" and
    /// a "quiet" NaN, and allows inspecting its "payload" (the unspecified bits in the bit pattern)
    /// and its sign. See the [specification of NaN bit patterns](f32#nan-bit-patterns) for more
    /// info.
    ///
    /// This constant is guaranteed to be a quiet NaN (on targets that follow the Rust assumptions
    /// that the quiet/signaling bit being set to 1 indicates a quiet NaN). Beyond that, nothing is
    /// guaranteed about the specific bit pattern chosen here: both payload and sign are arbitrary.
    /// The concrete bit pattern may change across Rust versions and target platforms.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const NAN: f16b = f16b::from_bits(0x7fc0);

    /// The mask of the bit used to encode the sign of an [`f16b`].
    ///
    /// This bit is set when the sign is negative and unset when the sign is
    /// positive.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const SIGN_MASK: u16 = 0x8000;

    /// The mask of the bits used to encode the exponent of an [`f16b`].
    ///
    /// Note that the exponent is stored as a biased value, with a bias of 127 for `f16b`.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const EXPONENT_MASK: u16 = 0x7f80;

    /// The mask of the bits used to encode the mantissa of an [`f16b`].
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MANTISSA_MASK: u16 = 0x007f;

    /// Maximum integer that can be represented exactly in an [`f16b`] value,
    /// with no other integer converting to the same floating point value.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MAX_EXACT_INTEGER: i16 = (1 << Self::MANTISSA_DIGITS) - 1;

    /// Minimum integer that can be represented exactly in an [`f16b`] value,
    /// with no other integer converting to the same floating point value.
    #[unstable(feature = "f16b", issue = "160630")]
    pub const MIN_EXACT_INTEGER: i16 = -Self::MAX_EXACT_INTEGER;

    /// Minimum representable positive value (min subnormal)
    #[unstable(feature = "f16b", issue = "160630")]
    const TINY_BITS: u16 = 0x1;

    /// Minimum representable negative value (min negative subnormal)
    #[unstable(feature = "f16b", issue = "160630")]
    const NEG_TINY_BITS: u16 = Self::TINY_BITS | Self::SIGN_MASK;

    /// Raw transmutation from `u16`.
    ///
    /// This is currently identical to `transmute::<u16, f16b>(v)` on all platforms.
    /// It turns out this is incredibly portable, for two reasons:
    ///
    /// * Floats and Ints have the same endianness on all supported platforms.
    /// * IEEE 754 very precisely specifies the bit layout of floats.
    ///
    /// However there is one caveat: prior to the 2008 version of IEEE 754, how
    /// to interpret the NaN signaling bit wasn't actually specified. Most platforms
    /// (notably x86 and ARM) picked the interpretation that was ultimately
    /// standardized in 2008, but some didn't (notably MIPS). As a result, all
    /// signaling NaNs on MIPS are quiet NaNs on x86, and vice-versa.
    ///
    /// Rather than trying to preserve signaling-ness cross-platform, this
    /// implementation favors preserving the exact bits. This means that
    /// any payloads encoded in NaNs will be preserved even if the result of
    /// this method is sent over the network from an x86 machine to a MIPS one.
    ///
    /// If the results of this method are only manipulated by the same
    /// architecture that produced them, then there is no portability concern.
    ///
    /// If the input isn't NaN, then there is no portability concern.
    ///
    /// If you don't care about signalingness (very likely), then there is no
    /// portability concern.
    ///
    /// Note that this function is distinct from `as` casting, which attempts to
    /// preserve the *numeric* value, and not the bitwise value.
    ///
    /// ```no_run
    /// #![feature(f16b)]
    /// # #[cfg(target_has_reliable_f16b)] {
    /// use core::num::f16b;
    ///
    /// let v = f16b::from_bits(0x4148);
    /// assert_eq!(f32::from(v), 12.5);
    /// # }
    /// ```
    #[inline]
    #[must_use]
    #[unstable(feature = "f16b", issue = "160630")]
    pub const fn from_bits(bits: u16) -> Self {
        // SAFETY: `f16b` and `u16` have the same size, and every bit pattern is valid.
        unsafe { mem::transmute(bits) }
    }

    /// Raw transmutation to `u16`.
    ///
    /// This is currently identical to `transmute::<f16b, u16>(self)` on all platforms.
    ///
    /// See [`from_bits`](#method.from_bits) for some discussion of the
    /// portability of this operation (there are almost no issues).
    ///
    /// Note that this function is distinct from `as` casting, which attempts to
    /// preserve the *numeric* value, and not the bitwise value.
    ///
    /// ```no_run
    /// #![feature(f16b)]
    /// # #[cfg(target_has_reliable_f16b)] {
    /// use core::num::f16b;
    ///
    /// assert_eq!(f16b::from_bits(0x4148).to_bits(), 0x4148);
    /// # }
    /// ```
    #[inline]
    #[unstable(feature = "f16b", issue = "160630")]
    #[must_use = "this returns the result of the operation, without modifying the original"]
    pub const fn to_bits(self) -> u16 {
        // SAFETY: `f16b` and `u16` have the same size, and every bit pattern is valid.
        unsafe { mem::transmute(self) }
    }
}

// FIXME(f16b) - This should be a `#[rustc_intrinsic]` using LLVM's `fpext`
// with this implementation constituting the fallback.
#[inline]
const fn widen(value: f16b) -> f32 {
    f32::from_bits((value.to_bits() as u32) << 16)
}

#[unstable(feature = "f16b", issue = "160630")]
impl Copy for f16b {}

#[unstable(feature = "f16b", issue = "160630")]
impl Clone for f16b {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

#[unstable(feature = "f16b", issue = "160630")]
impl Default for f16b {
    #[inline]
    fn default() -> Self {
        Self::from_bits(0)
    }
}

#[unstable(feature = "f16b", issue = "160630")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
const impl PartialEq for f16b {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        widen(*self).eq(&widen(*other))
    }
}

#[unstable(feature = "f16b", issue = "160630")]
impl PartialOrd for f16b {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<crate::cmp::Ordering> {
        widen(*self).partial_cmp(&widen(*other))
    }
}

#[unstable(feature = "f16b", issue = "160630")]
impl From<f16b> for f32 {
    #[inline]
    fn from(value: f16b) -> Self {
        widen(value)
    }
}

#[unstable(feature = "f16b", issue = "160630")]
impl fmt::Debug for f16b {
    #[inline]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&widen(*self), formatter)
    }
}

#[cfg(not(no_fp_fmt_parse))]
#[unstable(feature = "f16b", issue = "160630")]
impl fmt::LowerExp for f16b {
    #[inline]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerExp::fmt(&widen(*self), formatter)
    }
}

#[cfg(not(no_fp_fmt_parse))]
#[unstable(feature = "f16b", issue = "160630")]
impl fmt::UpperExp for f16b {
    #[inline]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::UpperExp::fmt(&widen(*self), formatter)
    }
}
