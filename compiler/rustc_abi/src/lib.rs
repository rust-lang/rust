// tidy-alphabetical-start
#![cfg_attr(feature = "nightly", allow(internal_features))]
#![cfg_attr(feature = "nightly", feature(register_tool))]
#![cfg_attr(feature = "nightly", feature(rustc_attrs))]
#![cfg_attr(feature = "nightly", feature(step_trait))]
#![cfg_attr(feature = "nightly", register_tool(lint))]
// tidy-alphabetical-end

/*! ABI handling for rustc

## What is an "ABI"?

Literally, "application binary interface", which means it is everything about how code interacts,
at the machine level, with other code. This means it technically covers all of the following:
- object binary format for e.g. relocations or offset tables
- in-memory layout of types
- procedure calling conventions

When we discuss "ABI" in the context of rustc, we are probably discussing calling conventions.
To describe those `rustc_abi` also covers type layout, as it must for values passed on the stack.
Despite `rustc_abi` being about calling conventions, it is good to remember these usages exist.
You will encounter all of them and more if you study target-specific codegen enough!
Even in general conversation, when someone says "the Rust ABI is unstable", it may allude to
either or both of
- `repr(Rust)` types have a mostly-unspecified layout
- `extern "Rust" fn(A) -> R` has an unspecified calling convention

## Crate Goal

ABI is a foundational concept, so the `rustc_abi` crate serves as an equally foundational crate.
It cannot carry all details relevant to an ABI: those permeate code generation and linkage.
Instead, `rustc_abi` is intended to provide the interface for reasoning about the binary interface.
It should contain traits and types that other crates then use in their implementation.
For example, a platform's `extern "C" fn` calling convention will be implemented in `rustc_target`
but `rustc_abi` contains the types for calculating layout and describing register-passing.
This makes it easier to describe things in the same way across targets, codegen backends, and
even other Rust compilers, such as rust-analyzer!

*/

use std::cmp::min;
use std::fmt;
#[cfg(feature = "nightly")]
use std::iter::Step;
use std::num::{NonZero, ParseIntError};
use std::ops::{Add, AddAssign, Mul, Sub};
use std::range::RangeInclusive;
use std::str::FromStr;

use bitflags::bitflags;
#[cfg(feature = "nightly")]
use rustc_data_structures::stable_hash::StableOrd;
#[cfg(feature = "nightly")]
use rustc_error_messages::{DiagArgValue, IntoDiagArg};
#[cfg(feature = "nightly")]
use rustc_errors::{Diag, DiagCtxtHandle, Diagnostic, Level, msg};
use rustc_hashes::Hash64;
use rustc_index::{Idx, IndexSlice, IndexVec};
#[cfg(feature = "nightly")]
use rustc_macros::{Decodable_NoContext, Encodable_NoContext, StableHash};
#[cfg(feature = "nightly")]
use rustc_span::{Symbol, sym};

mod callconv;
mod canon_abi;
mod extern_abi;
mod layout;
#[cfg(test)]
mod tests;
mod wrapping_range;

pub use callconv::{Heterogeneous, HomogeneousAggregate, Reg, RegKind};
pub use canon_abi::{ArmCall, CanonAbi, InterruptKind, X86Call};
#[cfg(feature = "nightly")]
pub use extern_abi::CVariadicStatus;
pub use extern_abi::{ExternAbi, all_names};
pub use layout::{
    FIRST_VARIANT, FieldIdx, LayoutCalculator, LayoutCalculatorError, PackCoroutineLayout,
    VariantIdx,
};
#[cfg(feature = "nightly")]
pub use layout::{Layout, TyAbiInterface, TyAndLayout};
pub use wrapping_range::WrappingRange;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub struct ReprFlags(u8);

bitflags! {
    impl ReprFlags: u8 {
        const IS_C               = 1 << 0;
        const IS_SIMD            = 1 << 1;
        const IS_TRANSPARENT     = 1 << 2;
        /// Internal only for now. If true, don't reorder fields.
        /// On its own it does not prevent ABI optimizations.
        const IS_LINEAR          = 1 << 3;
        /// If true, the type's crate has opted into layout randomization.
        /// Other flags can still inhibit reordering and thus randomization.
        /// The seed stored in `ReprOptions.field_shuffle_seed`.
        ///
        /// `repr(Rust)` structs with only zero-sized fields, single-variant `repr(Rust)` enums with only
        /// zero-sized fields, and zero-variant `repr(Rust)` enums must remain zero-sized as per
        /// T-lang decisions in https://github.com/rust-lang/reference/pull/2262 and https://github.com/rust-lang/reference/pull/2293
        const RANDOMIZE_LAYOUT   = 1 << 4;
        /// If true, the type is always passed indirectly by non-Rustic ABIs.
        /// See [`TyAndLayout::pass_indirectly_in_non_rustic_abis`] for details.
        const PASS_INDIRECTLY_IN_NON_RUSTIC_ABIS = 1 << 5;
        const IS_SCALABLE        = 1 << 6;
         // Any of these flags being set prevent field reordering optimisation.
        const FIELD_ORDER_UNOPTIMIZABLE = ReprFlags::IS_C.bits()
                                 | ReprFlags::IS_SIMD.bits()
                                 | ReprFlags::IS_SCALABLE.bits()
                                 | ReprFlags::IS_LINEAR.bits();
        const ABI_UNOPTIMIZABLE = ReprFlags::IS_C.bits() | ReprFlags::IS_SIMD.bits();
    }
}

// This is the same as `rustc_data_structures::external_bitflags_debug` but without the
// `rustc_data_structures` to make it build on stable.
impl std::fmt::Debug for ReprFlags {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        bitflags::parser::to_writer(self, f)
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub enum Signedness {
    Unsigned,
    Signed,
}

impl Signedness {
    pub fn is_signed(self) -> bool {
        match self {
            Self::Signed => true,
            Self::Unsigned => false,
        }
    }

    pub fn is_unsigned(self) -> bool {
        !self.is_signed()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub enum IntegerType {
    /// Pointer-sized integer type, i.e. `isize` and `usize`.
    Pointer(Signedness),
    /// Fixed-sized integer type, e.g. `i8`, `u32`, `i128`.
    Fixed(Integer, Signedness),
}

impl IntegerType {
    pub fn signedness(self) -> Signedness {
        match self {
            IntegerType::Pointer(b) => b,
            IntegerType::Fixed(_, b) => b,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub enum ScalableElt {
    /// `N` in `rustc_scalable_vector(N)` - the element count of the scalable vector
    ElementCount(u16),
    /// `rustc_scalable_vector` w/out `N`, used for tuple types of scalable vectors that only
    /// contain other scalable vectors
    Container,
}

/// Represents the repr options provided by the user.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub struct ReprOptions {
    pub int: Option<IntegerType>,
    pub align: Option<Align>,
    pub pack: Option<Align>,
    pub flags: ReprFlags,
    /// `#[rustc_scalable_vector]`
    pub scalable: Option<ScalableElt>,
    /// The seed to be used for randomizing a type's layout
    ///
    /// Note: This could technically be a `u128` which would
    /// be the "most accurate" hash as it'd encompass the item and crate
    /// hash without loss, but it does pay the price of being larger.
    /// Everything's a tradeoff, a 64-bit seed should be sufficient for our
    /// purposes (primarily `-Z randomize-layout`)
    pub field_shuffle_seed: Hash64,
}

impl ReprOptions {
    #[inline]
    pub fn simd(&self) -> bool {
        self.flags.contains(ReprFlags::IS_SIMD)
    }

    #[inline]
    pub fn scalable(&self) -> bool {
        self.flags.contains(ReprFlags::IS_SCALABLE)
    }

    #[inline]
    pub fn c(&self) -> bool {
        self.flags.contains(ReprFlags::IS_C)
    }

    /// Returns whether this is (implicitly or explicitly) `repr(Rust)`, i.e., its layout
    /// is defined by Rust and we make no stable commitments.
    #[inline]
    pub fn rust(&self) -> bool {
        // `linear` is currently just an internal flag we set on Box; that's still `repr(Rust)`.
        !self.c() & !self.simd() & !self.scalable() & !self.transparent() & self.int.is_none()
    }

    #[inline]
    pub fn packed(&self) -> bool {
        self.pack.is_some()
    }

    #[inline]
    pub fn transparent(&self) -> bool {
        self.flags.contains(ReprFlags::IS_TRANSPARENT)
    }

    #[inline]
    pub fn linear(&self) -> bool {
        self.flags.contains(ReprFlags::IS_LINEAR)
    }

    /// Returns the discriminant type, given these `repr` options.
    /// This must only be called on enums!
    ///
    /// This is the "typeck type" of the discriminant, which is effectively the maximum size:
    /// discriminant values will be wrapped to fit (with a lint). Layout can later decide to use a
    /// smaller type for the tag that stores the discriminant at runtime and that will work just
    /// fine, it just induces casts when getting/setting the discriminant.
    pub fn discr_type(&self) -> IntegerType {
        self.int.unwrap_or(IntegerType::Pointer(Signedness::Signed))
    }

    /// Returns `true` if this `#[repr()]` should inhabit "smart enum
    /// layout" optimizations, such as representing `Foo<&T>` as a
    /// single pointer.
    pub fn inhibit_enum_layout_opt(&self) -> bool {
        self.c() || self.int.is_some()
    }

    pub fn inhibit_newtype_abi_optimization(&self) -> bool {
        self.flags.intersects(ReprFlags::ABI_UNOPTIMIZABLE)
    }

    /// Returns `true` if this `#[repr()]` guarantees a fixed field order,
    /// e.g. `repr(C)` or `repr(<int>)`.
    pub fn inhibit_struct_field_reordering(&self) -> bool {
        self.flags.intersects(ReprFlags::FIELD_ORDER_UNOPTIMIZABLE) || self.int.is_some()
    }

    /// Returns `true` if this type is valid for reordering and `-Z randomize-layout`
    /// was enabled for its declaration crate.
    pub fn can_randomize_type_layout(&self) -> bool {
        !self.inhibit_struct_field_reordering() && self.flags.contains(ReprFlags::RANDOMIZE_LAYOUT)
    }

    /// Returns `true` if this `#[repr()]` should inhibit union ABI optimisations.
    pub fn inhibits_union_abi_opt(&self) -> bool {
        self.c()
    }

    /// Ensures two `repr` are equal up to the seed.
    pub fn equal_up_to_seed(&self, other: &Self) -> bool {
        let ReprOptions { int, align, pack, flags, scalable, field_shuffle_seed: _ } = *self;
        int == other.int
            && align == other.align
            && pack == other.pack
            && flags == other.flags
            && scalable == other.scalable
    }
}

/// The maximum supported number of lanes in a SIMD vector.
///
/// This value is selected based on backend support:
/// * LLVM does not appear to have a vector width limit.
/// * Cranelift stores the base-2 log of the lane count in a 4 bit integer.
pub const MAX_SIMD_LANES: u16 = 1 << 0xF;

/// The number of lanes in a [`BackendRepr::SimdVector`], `1..=`[`MAX_SIMD_LANES`].
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub struct BackendLaneCount(NonZero<u16>);

impl BackendLaneCount {
    pub fn new<N>(count: u64) -> Result<Self, LayoutCalculatorError<N>> {
        let Ok(count @ ..=MAX_SIMD_LANES) = u16::try_from(count) else {
            return Err(LayoutCalculatorError::OversizedSimdType {
                max_lanes: crate::MAX_SIMD_LANES.into(),
            });
        };
        if let Some(count) = NonZero::new(count) {
            Ok(BackendLaneCount(count))
        } else {
            Err(LayoutCalculatorError::ZeroLengthSimdType)
        }
    }

    #[inline]
    pub fn is_power_of_two(self) -> bool {
        self.0.is_power_of_two()
    }

    #[inline]
    pub fn as_u64(self) -> u64 {
        self.0.get().into()
    }

    #[inline]
    pub fn as_u32(self) -> u32 {
        self.0.get().into()
    }
}

/// How pointers are represented in a given address space
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PointerSpec {
    /// The size of the bitwise representation of the pointer.
    pointer_size: Size,
    /// The alignment of pointers for this address space
    pointer_align: Align,
    /// The size of the value a pointer can be offset by in this address space.
    pointer_offset: Size,
    /// Pointers into this address space contain extra metadata
    /// FIXME(workingjubilee): Consider adequately reflecting this in the compiler?
    _is_fat: bool,
}

/// Parsed [Data layout](https://llvm.org/docs/LangRef.html#data-layout)
/// for a target, which contains everything needed to compute layouts.
#[derive(Debug, PartialEq, Eq)]
pub struct TargetDataLayout {
    pub endian: Endian,
    pub i16_align: Align,
    pub i32_align: Align,
    pub i64_align: Align,
    pub i128_align: Align,
    pub f16_align: Align,
    pub f32_align: Align,
    pub f64_align: Align,
    pub x87_f80_align: Align,
    pub f128_align: Align,

    /// Alignments for vector types.
    pub vector_align: Vec<(Size, Align)>,

    pub default_address_space: AddressSpace,
    pub default_address_space_pointer_spec: PointerSpec,

    /// Address space information of all known address spaces.
    ///
    /// # Note
    ///
    /// This vector does not contain the [`PointerSpec`] relative to the default address space,
    /// which instead lives in [`Self::default_address_space_pointer_spec`].
    address_space_info: Vec<(AddressSpace, PointerSpec)>,

    pub instruction_address_space: AddressSpace,

    /// Minimum size of #[repr(C)] enums (default c_int::BITS, usually 32)
    /// Note: This isn't in LLVM's data layout string, it is `short_enum`
    /// so the only valid spec for LLVM is c_int::BITS or 8
    pub c_enum_min_size: Integer,
}

pub enum TargetDataLayoutError<'a> {
    InvalidAddressSpace { addr_space: &'a str, cause: &'a str, err: ParseIntError },
    InvalidBits { kind: &'a str, bit: &'a str, cause: &'a str, err: ParseIntError },
    InvalidSize { cause: &'a str, bits: u64 },
    MissingAlignment { cause: &'a str },
    InvalidAlignment { cause: &'a str, err: AlignFromBytesError },
    AlignmentTooLargeForType { cause: &'a str, align: Align },
    InconsistentTargetArchitecture { dl: &'a str, target: &'a str },
    InconsistentTargetPointerWidth { pointer_size: u64, target: u16 },
    InvalidBitsSize { err: String },
    UnknownPointerSpecification { err: String },
    DuplicateSpec { cause: &'a str },
    MissingEndian,
}

#[cfg(feature = "nightly")]
impl Diagnostic<'_> for TargetDataLayoutError<'_> {
    fn into_diag(self, dcx: DiagCtxtHandle<'_>, level: Level) -> Diag<'_> {
        match self {
            TargetDataLayoutError::InvalidAddressSpace { addr_space, err, cause } => {
                Diag::new(dcx, level, msg!("invalid address space `{$addr_space}` for `{$cause}` in \"data-layout\": {$err}"))
                    .with_arg("addr_space", addr_space)
                    .with_arg("cause", cause)
                    .with_arg("err", err)
            }
            TargetDataLayoutError::InvalidBits { kind, bit, cause, err } => {
                Diag::new(dcx, level, msg!("invalid {$kind} `{$bit}` for `{$cause}` in \"data-layout\": {$err}"))
                    .with_arg("kind", kind)
                    .with_arg("bit", bit)
                    .with_arg("cause", cause)
                    .with_arg("err", err)
            }
            TargetDataLayoutError::InvalidSize { cause, bits } => {
                Diag::new(dcx, level, msg!("size {$bits} bits for `{$cause}` in \"data-layout\" is not a multiple of 8"))
                    .with_arg("bits", bits)
                    .with_arg("cause", cause)
            }
            TargetDataLayoutError::MissingAlignment { cause } => {
                Diag::new(dcx, level, msg!("missing alignment for `{$cause}` in \"data-layout\""))
                    .with_arg("cause", cause)
            }
            TargetDataLayoutError::InvalidAlignment { cause, err } => {
                Diag::new(dcx, level, msg!("invalid alignment for `{$cause}` in \"data-layout\": {$err}"))
                    .with_arg("cause", cause)
                    .with_arg("err", err.to_string())
            }
            TargetDataLayoutError::AlignmentTooLargeForType { cause, align } => {
                Diag::new(dcx, level, msg!("alignment of `{$align}` bytes in \"data-layout\" is too large for `{$cause}`")).with_arg("align", align.bytes()).with_arg("cause", cause)
            }
            TargetDataLayoutError::InconsistentTargetArchitecture { dl, target } => {
                Diag::new(dcx, level, msg!("inconsistent target specification: \"data-layout\" claims architecture is {$dl}-endian, while \"target-endian\" is `{$target}`"))
                    .with_arg("dl", dl).with_arg("target", target)
            }
            TargetDataLayoutError::InconsistentTargetPointerWidth { pointer_size, target } => {
                Diag::new(dcx, level, msg!("inconsistent target specification: \"data-layout\" claims pointers are {$pointer_size}-bit, while \"target-pointer-width\" is `{$target}`"))
                    .with_arg("pointer_size", pointer_size).with_arg("target", target)
            }
            TargetDataLayoutError::InvalidBitsSize { err } => {
                Diag::new(dcx, level, msg!("{$err}")).with_arg("err", err)
            }
            TargetDataLayoutError::UnknownPointerSpecification { err } => {
                Diag::new(dcx, level, msg!("unknown pointer specification `{$err}` in datalayout string"))
                    .with_arg("err", err)
            }
            TargetDataLayoutError::DuplicateSpec { cause } => {
                Diag::new(dcx, level, msg!("duplicate `{$cause}` in \"data-layout\""))
                    .with_arg("cause", cause)
            },
            TargetDataLayoutError::MissingEndian => Diag::new(dcx, level, msg!("missing target endianness in \"data-layout\"")),
        }
    }
}

impl TargetDataLayout {
    /// Parse data layout from an
    /// [llvm data layout string](https://llvm.org/docs/LangRef.html#data-layout)
    ///
    /// `c_enum_min_size` is always set to the `c_enum_min_size` passed to this function.
    pub fn parse_from_llvm_data_layout_string<'a>(
        input: &'a str,
        default_address_space: AddressSpace,
        c_enum_min_size: Integer,
    ) -> Result<TargetDataLayout, TargetDataLayoutError<'a>> {
        // Parse an address space index from a string.
        let parse_address_space = |s: &'a str, cause: &'a str| {
            s.parse::<u32>().map(AddressSpace).map_err(|err| {
                TargetDataLayoutError::InvalidAddressSpace { addr_space: s, cause, err }
            })
        };

        // Parse a bit count from a string.
        let parse_bits = |s: &'a str, kind: &'a str, cause: &'a str| {
            s.parse::<u64>().map_err(|err| TargetDataLayoutError::InvalidBits {
                kind,
                bit: s,
                cause,
                err,
            })
        };

        // Parse a size string.
        let parse_size = |s: &'a str, cause: &'a str| {
            parse_bits(s, "size", cause).and_then(|size| {
                Size::try_from_bits(size)
                    .ok_or(TargetDataLayoutError::InvalidSize { cause, bits: size })
            })
        };

        // Parse an alignment string.
        let parse_align_str = |s: &'a str, cause: &'a str, size_bits: u64| {
            let align_from_bits = |bits| {
                Align::from_bits(bits)
                    .map_err(|err| TargetDataLayoutError::InvalidAlignment { cause, err })
            };
            let align_bits = parse_bits(s, "alignment", cause)?;
            let align = align_from_bits(align_bits)?;
            let max_align_bytes = size_bits.div_ceil(8).next_power_of_two();
            if align.bytes() > max_align_bytes {
                Err(TargetDataLayoutError::AlignmentTooLargeForType { cause, align })
            } else {
                Ok(align)
            }
        };

        // Parse an alignment sequence, possibly in the form `<align>[:<preferred_alignment>]`,
        // ignoring the secondary alignment specifications.
        let parse_align_seq = |s: &[&'a str], cause: &'a str, size_bits: u64| {
            if s.is_empty() {
                return Err(TargetDataLayoutError::MissingAlignment { cause });
            }
            parse_align_str(s[0], cause, size_bits)
        };

        fn set_option<'a, T>(
            existing: &mut Option<T>,
            value: T,
            cause: &'a str,
        ) -> Result<(), TargetDataLayoutError<'a>> {
            if existing.is_some() {
                return Err(TargetDataLayoutError::DuplicateSpec { cause });
            }
            *existing = Some(value);
            Ok(())
        }

        let mut endian = None;
        let mut i16_align = None;
        let mut i32_align = None;
        let mut i64_align = None;
        // First element of tuple is alignment, second is the source of the alignment in bits.
        let mut i128_align = None;
        let mut f16_align = None;
        let mut f32_align = None;
        let mut f64_align = None;
        let mut x87_f80_align = None;
        let mut f128_align = None;
        let mut vector_align = vec![];
        let mut default_address_space_pointer_spec = None;
        let mut address_space_info = vec![];
        let mut instruction_address_space = None;

        for spec in input.split('-') {
            let spec_parts = spec.split(':').collect::<Vec<_>>();

            match spec_parts.as_slice() {
                ["e"] => set_option(&mut endian, Endian::Little, "e")?,
                ["E"] => set_option(&mut endian, Endian::Big, "E")?,
                [p] if let Some(address_space) = p.strip_prefix('P') => {
                    set_option(
                        &mut instruction_address_space,
                        parse_address_space(address_space, "P")?,
                        "P",
                    )?;
                }
                // Allow "0" as an alignment for the required aggregate alignment.
                ["a", "0", ..] => {}
                ["a", align @ ..] => {
                    // This ensures that the required aggregate alignment is 1 byte.
                    parse_align_seq(align, "a", 0)?;
                }
                ["f16", align @ ..] => {
                    set_option(&mut f16_align, parse_align_seq(align, "f16", 16)?, "f16")?;
                }
                ["f32", align @ ..] => {
                    set_option(&mut f32_align, parse_align_seq(align, "f32", 32)?, "f32")?;
                }
                ["f64", align @ ..] => {
                    set_option(&mut f64_align, parse_align_seq(align, "f64", 64)?, "f64")?;
                }
                ["f80", align @ ..] => {
                    set_option(&mut x87_f80_align, parse_align_seq(align, "f80", 80)?, "f80")?;
                }
                ["f128", align @ ..] => {
                    set_option(&mut f128_align, parse_align_seq(align, "f128", 128)?, "f128")?;
                }
                [cause, size, rest @ ..] if let Some(p) = cause.strip_prefix("p") => {
                    // Some targets, such as CHERI, use the 'f' suffix in the p- spec to signal that
                    // they use 'fat' pointers. The resulting prefix may look like `pf<addr_space>`.
                    let (p, is_fat) = p.strip_prefix('f').map_or((p, false), |p| (p, true));

                    // However, we currently don't take into account further specifications:
                    // an error is emitted instead.
                    if p.starts_with(char::is_alphabetic) {
                        return Err(TargetDataLayoutError::UnknownPointerSpecification {
                            err: p.to_string(),
                        });
                    }

                    let addr_space = if !p.is_empty() {
                        parse_address_space(p, "p")?
                    } else {
                        AddressSpace::ZERO
                    };

                    let pointer_size = parse_size(size, cause)?;
                    let pointer_align = parse_align_seq(rest, cause, pointer_size.bits())?;
                    let pointer_offset = match rest.get(2) {
                        Some(offset) => parse_size(offset, cause)?,
                        None => pointer_size,
                    };
                    let info = PointerSpec {
                        pointer_offset,
                        pointer_size,
                        pointer_align,
                        _is_fat: is_fat,
                    };
                    if addr_space == default_address_space {
                        set_option(&mut default_address_space_pointer_spec, info, cause)?;
                    } else {
                        if address_space_info.iter().any(|(a, _)| *a == addr_space) {
                            return Err(TargetDataLayoutError::DuplicateSpec { cause });
                        }
                        address_space_info.push((addr_space, info));
                    }
                }

                [cause, align @ ..] if let Some(size) = cause.strip_prefix('i') => {
                    let Ok(bits) = size.parse::<u64>() else {
                        parse_size(size, "i")?; // For the user error.
                        unreachable!();
                    };
                    let a = parse_align_seq(align, cause, bits)?;
                    match bits {
                        // i1 and i8 always have an alignment of 1 byte - this has already been
                        // checked by `parse_align_seq` above.
                        16 => set_option(&mut i16_align, a, "i16")?,
                        32 => set_option(&mut i32_align, a, "i32")?,
                        64 => set_option(&mut i64_align, a, "i64")?,
                        _ => {}
                    }
                    if bits >= 64 && bits <= 128 {
                        // Default alignment for i128 is decided by taking the alignment of
                        // largest-sized i{64..=128}.
                        if let Some((_, src)) = i128_align {
                            if bits == src {
                                // Duplicate iN
                                return Err(TargetDataLayoutError::DuplicateSpec { cause });
                            }
                            if bits < src {
                                // Existing value takes priority.
                                continue;
                            }
                        }
                        i128_align = Some((a, bits));
                    }
                }
                [cause, align @ ..] if let Some(size) = cause.strip_prefix('v') => {
                    let v_size = parse_size(size, "v")?;
                    let a = parse_align_seq(align, cause, v_size.bits())?;
                    if vector_align.iter().any(|(size, _)| *size == v_size) {
                        return Err(TargetDataLayoutError::DuplicateSpec { cause });
                    }
                    vector_align.push((v_size, a));
                }
                _ => {} // Ignore everything else.
            }
        }

        let mut dl = {
            let align = |bits| Align::from_bits(bits).unwrap();
            // These are the defaults LLVM uses when the target spec doesn't specify a value.
            if !vector_align.iter().any(|(s, _)| *s == Size::from_bits(64)) {
                vector_align.push((Size::from_bits(64), align(64)));
            }
            if !vector_align.iter().any(|(s, _)| *s == Size::from_bits(128)) {
                vector_align.push((Size::from_bits(128), align(128)));
            }
            TargetDataLayout {
                endian: endian.ok_or(TargetDataLayoutError::MissingEndian)?,
                i16_align: i16_align.unwrap_or(align(16)),
                i32_align: i32_align.unwrap_or(align(32)),
                i64_align: i64_align.unwrap_or(align(32)),
                i128_align: i128_align.map(|(a, _)| a).unwrap_or(align(32)),
                f16_align: f16_align.unwrap_or(align(16)),
                f32_align: f32_align.unwrap_or(align(32)),
                f64_align: f64_align.unwrap_or(align(64)),
                x87_f80_align: x87_f80_align.unwrap_or(align(128)),
                f128_align: f128_align.unwrap_or(align(128)),
                vector_align,
                default_address_space,
                default_address_space_pointer_spec: default_address_space_pointer_spec.unwrap_or(
                    PointerSpec {
                        pointer_size: Size::from_bits(64),
                        pointer_align: align(64),
                        pointer_offset: Size::from_bits(64),
                        _is_fat: false,
                    },
                ),
                address_space_info,
                instruction_address_space: instruction_address_space.unwrap_or(AddressSpace::ZERO),
                c_enum_min_size,
            }
        };

        // Inherit, if not given, address space information for specific LLVM elements from the
        // default data address space.
        if (dl.instruction_address_space != dl.default_address_space)
            && dl
                .address_space_info
                .iter()
                .find(|(a, _)| *a == dl.instruction_address_space)
                .is_none()
        {
            dl.address_space_info
                .push((dl.instruction_address_space, dl.default_address_space_pointer_spec));
        }

        Ok(dl)
    }

    /// Returns **exclusive** upper bound on object size in bytes, in the default data address
    /// space.
    ///
    /// The theoretical maximum object size is defined as the maximum positive `isize` value.
    /// This ensures that the `offset` semantics remain well-defined by allowing it to correctly
    /// index every address within an object along with one byte past the end, along with allowing
    /// `isize` to store the difference between any two pointers into an object.
    ///
    /// LLVM uses a 64-bit integer to represent object size in *bits*, but we care only for bytes,
    /// so we adopt such a more-constrained size bound due to its technical limitations.
    #[inline]
    pub fn obj_size_bound(&self) -> u64 {
        match self.pointer_size().bits() {
            16 => 1 << 15,
            32 => 1 << 31,
            64 => 1 << 61,
            bits => panic!("obj_size_bound: unknown pointer bit size {bits}"),
        }
    }

    /// Returns **exclusive** upper bound on object size in bytes.
    ///
    /// The theoretical maximum object size is defined as the maximum positive `isize` value.
    /// This ensures that the `offset` semantics remain well-defined by allowing it to correctly
    /// index every address within an object along with one byte past the end, along with allowing
    /// `isize` to store the difference between any two pointers into an object.
    ///
    /// LLVM uses a 64-bit integer to represent object size in *bits*, but we care only for bytes,
    /// so we adopt such a more-constrained size bound due to its technical limitations.
    #[inline]
    pub fn obj_size_bound_in(&self, address_space: AddressSpace) -> u64 {
        match self.pointer_size_in(address_space).bits() {
            16 => 1 << 15,
            32 => 1 << 31,
            64 => 1 << 61,
            bits => panic!("obj_size_bound: unknown pointer bit size {bits}"),
        }
    }

    #[inline]
    pub fn ptr_sized_integer(&self) -> Integer {
        use Integer::*;
        match self.pointer_offset().bits() {
            16 => I16,
            32 => I32,
            64 => I64,
            bits => panic!("ptr_sized_integer: unknown pointer bit size {bits}"),
        }
    }

    #[inline]
    pub fn ptr_sized_integer_in(&self, address_space: AddressSpace) -> Integer {
        use Integer::*;
        match self.pointer_offset_in(address_space).bits() {
            16 => I16,
            32 => I32,
            64 => I64,
            bits => panic!("ptr_sized_integer: unknown pointer bit size {bits}"),
        }
    }

    /// psABI-mandated alignment for a vector type, if any
    #[inline]
    fn c_vector_align(&self, vec_size: Size) -> Option<Align> {
        self.vector_align
            .iter()
            .find(|(size, _align)| *size == vec_size)
            .map(|(_size, align)| *align)
    }

    /// Rust-assigned alignment of any vector type
    ///
    /// When the shape of a vector matches that in a C psABI, we *must* agree when performing FFI.
    /// This currently answers correctly for C compatibility purposes as it is a useful default.
    /// Otherwise this choice is arbitrary, as vector types do not necessarily match hardware so
    /// this can conjure "imaginary" answers that just happen to be convenient for us.
    ///
    /// Importantly, Rust vector alignment is not required to be monotonic between vector sizes,
    /// even though it currently is.
    #[inline]
    pub fn rust_vector_align(&self, vec_size: Size) -> Align {
        self.c_vector_align(vec_size)
            .unwrap_or(Align::from_bytes(vec_size.bytes().next_power_of_two()).unwrap())
    }

    /// Get the pointer size in the default data address space.
    #[inline]
    pub fn pointer_size(&self) -> Size {
        self.default_address_space_pointer_spec.pointer_size
    }

    /// Get the pointer size in a specific address space.
    #[inline]
    pub fn pointer_size_in(&self, c: AddressSpace) -> Size {
        if c == self.default_address_space {
            return self.default_address_space_pointer_spec.pointer_size;
        }

        if let Some(e) = self.address_space_info.iter().find(|(a, _)| a == &c) {
            e.1.pointer_size
        } else {
            panic!("Use of unknown address space {c:?}");
        }
    }

    /// Get the pointer index in the default data address space.
    #[inline]
    pub fn pointer_offset(&self) -> Size {
        self.default_address_space_pointer_spec.pointer_offset
    }

    /// Get the pointer index in a specific address space.
    #[inline]
    pub fn pointer_offset_in(&self, c: AddressSpace) -> Size {
        if c == self.default_address_space {
            return self.default_address_space_pointer_spec.pointer_offset;
        }

        if let Some(e) = self.address_space_info.iter().find(|(a, _)| a == &c) {
            e.1.pointer_offset
        } else {
            panic!("Use of unknown address space {c:?}");
        }
    }

    /// Get the pointer alignment in the default data address space.
    #[inline]
    pub fn pointer_align(&self) -> Align {
        self.default_address_space_pointer_spec.pointer_align
    }

    /// Get the pointer alignment in a specific address space.
    #[inline]
    pub fn pointer_align_in(&self, c: AddressSpace) -> Align {
        if c == self.default_address_space {
            self.default_address_space_pointer_spec.pointer_align
        } else if let Some(e) = self.address_space_info.iter().find(|(a, _)| a == &c) {
            e.1.pointer_align
        } else {
            panic!("Use of unknown address space {c:?}");
        }
    }
}

pub trait HasDataLayout {
    fn data_layout(&self) -> &TargetDataLayout;
}

impl HasDataLayout for TargetDataLayout {
    #[inline]
    fn data_layout(&self) -> &TargetDataLayout {
        self
    }
}

// used by rust-analyzer
impl HasDataLayout for &TargetDataLayout {
    #[inline]
    fn data_layout(&self) -> &TargetDataLayout {
        (**self).data_layout()
    }
}

/// Endianness of the target, which must match cfg(target-endian).
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Little => "little",
            Self::Big => "big",
        }
    }

    #[cfg(feature = "nightly")]
    pub fn desc_symbol(&self) -> Symbol {
        match self {
            Self::Little => sym::little,
            Self::Big => sym::big,
        }
    }
}

impl fmt::Debug for Endian {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Endian {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "little" => Ok(Self::Little),
            "big" => Ok(Self::Big),
            _ => Err(format!(r#"unknown endian: "{s}""#)),
        }
    }
}

/// Size of a type in bytes.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub struct Size {
    raw: u64,
}

#[cfg(feature = "nightly")]
impl StableOrd for Size {
    const CAN_USE_UNSTABLE_SORT: bool = true;

    // `Ord` is implemented as just comparing numerical values and numerical values
    // are not changed by (de-)serialization.
    const THIS_IMPLEMENTATION_HAS_BEEN_TRIPLE_CHECKED: () = ();
}

// This is debug-printed a lot in larger structs, don't waste too much space there
impl fmt::Debug for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Size({} bytes)", self.bytes())
    }
}

impl Size {
    pub const ZERO: Size = Size { raw: 0 };

    pub fn try_from_bits(bits: u64) -> Option<Self> {
        // FIXME: Use `div_exact` once it is stable.
        bits.is_multiple_of(8).then_some(Size { raw: bits / 8 })
    }

    /// Create a `Size` from a number of bits. Will panic if `bits` is not a multiple of 8, or if
    /// `bits` cannot be converted to a `u64`.
    pub fn from_bits(bits: impl TryInto<u64>) -> Size {
        let bits = bits.try_into().ok().unwrap();
        Self::try_from_bits(bits)
            .unwrap_or_else(|| panic!("{bits} bits is not a whole number of bytes"))
    }

    #[inline]
    pub fn from_bytes(bytes: impl TryInto<u64>) -> Size {
        let bytes: u64 = bytes.try_into().ok().unwrap();
        Size { raw: bytes }
    }

    #[inline]
    pub fn bytes(self) -> u64 {
        self.raw
    }

    #[inline]
    pub fn bytes_usize(self) -> usize {
        self.bytes().try_into().unwrap()
    }

    #[inline]
    pub fn bits(self) -> u64 {
        #[cold]
        fn overflow(bytes: u64) -> ! {
            panic!("Size::bits: {bytes} bytes in bits doesn't fit in u64")
        }

        self.bytes().checked_mul(8).unwrap_or_else(|| overflow(self.bytes()))
    }

    #[inline]
    pub fn bits_usize(self) -> usize {
        self.bits().try_into().unwrap()
    }

    #[inline]
    pub fn align_to(self, align: Align) -> Size {
        let mask = align.bytes() - 1;
        Size::from_bytes((self.bytes() + mask) & !mask)
    }

    #[inline]
    pub fn is_aligned(self, align: Align) -> bool {
        let mask = align.bytes() - 1;
        self.bytes() & mask == 0
    }

    #[inline]
    pub fn checked_add<C: HasDataLayout>(self, offset: Size, cx: &C) -> Option<Size> {
        let dl = cx.data_layout();

        let bytes = self.bytes().checked_add(offset.bytes())?;

        if bytes < dl.obj_size_bound() { Some(Size::from_bytes(bytes)) } else { None }
    }

    #[inline]
    pub fn checked_mul<C: HasDataLayout>(self, count: u64, cx: &C) -> Option<Size> {
        let dl = cx.data_layout();

        let bytes = self.bytes().checked_mul(count)?;
        if bytes < dl.obj_size_bound() { Some(Size::from_bytes(bytes)) } else { None }
    }

    /// Truncates `value` to `self` bits and then sign-extends it to 128 bits
    /// (i.e., if it is negative, fill with 1's on the left).
    #[inline]
    pub fn sign_extend(self, value: u128) -> i128 {
        let size = self.bits();
        if size == 0 {
            // Truncated until nothing is left.
            return 0;
        }
        // Sign-extend it.
        let shift = 128 - size;
        // Shift the unsigned value to the left, then shift back to the right as signed
        // (essentially fills with sign bit on the left).
        ((value << shift) as i128) >> shift
    }

    /// Truncates `value` to `self` bits.
    #[inline]
    pub fn truncate(self, value: u128) -> u128 {
        let size = self.bits();
        if size == 0 {
            // Truncated until nothing is left.
            return 0;
        }
        let shift = 128 - size;
        // Truncate (shift left to drop out leftover values, shift right to fill with zeroes).
        (value << shift) >> shift
    }

    #[inline]
    pub fn signed_int_min(&self) -> i128 {
        self.sign_extend(1_u128 << (self.bits() - 1))
    }

    #[inline]
    pub fn signed_int_max(&self) -> i128 {
        i128::MAX >> (128 - self.bits())
    }

    #[inline]
    pub fn unsigned_int_max(&self) -> u128 {
        u128::MAX >> (128 - self.bits())
    }
}

// Panicking addition, subtraction and multiplication for convenience.
// Avoid during layout computation, return `LayoutError` instead.

impl Add for Size {
    type Output = Size;
    #[inline]
    fn add(self, other: Size) -> Size {
        Size::from_bytes(self.bytes().checked_add(other.bytes()).unwrap_or_else(|| {
            panic!("Size::add: {} + {} doesn't fit in u64", self.bytes(), other.bytes())
        }))
    }
}

impl Sub for Size {
    type Output = Size;
    #[inline]
    fn sub(self, other: Size) -> Size {
        Size::from_bytes(self.bytes().checked_sub(other.bytes()).unwrap_or_else(|| {
            panic!("Size::sub: {} - {} would result in negative size", self.bytes(), other.bytes())
        }))
    }
}

impl Mul<Size> for u64 {
    type Output = Size;
    #[inline]
    fn mul(self, size: Size) -> Size {
        size * self
    }
}

impl Mul<u64> for Size {
    type Output = Size;
    #[inline]
    fn mul(self, count: u64) -> Size {
        match self.bytes().checked_mul(count) {
            Some(bytes) => Size::from_bytes(bytes),
            None => panic!("Size::mul: {} * {} doesn't fit in u64", self.bytes(), count),
        }
    }
}

impl AddAssign for Size {
    #[inline]
    fn add_assign(&mut self, other: Size) {
        *self = *self + other;
    }
}

#[cfg(feature = "nightly")]
impl Step for Size {
    #[inline]
    fn steps_between(start: &Self, end: &Self) -> (usize, Option<usize>) {
        u64::steps_between(&start.bytes(), &end.bytes())
    }

    #[inline]
    fn forward_checked(start: Self, count: usize) -> Option<Self> {
        u64::forward_checked(start.bytes(), count).map(Self::from_bytes)
    }

    #[inline]
    fn forward_overflowing(start: Self, count: usize) -> (Self, bool) {
        let (s, o) = u64::forward_overflowing(start.bytes(), count);
        (Self::from_bytes(s), o)
    }

    #[inline]
    fn forward(start: Self, count: usize) -> Self {
        Self::from_bytes(u64::forward(start.bytes(), count))
    }

    #[inline]
    unsafe fn forward_unchecked(start: Self, count: usize) -> Self {
        Self::from_bytes(unsafe { u64::forward_unchecked(start.bytes(), count) })
    }

    #[inline]
    fn backward_checked(start: Self, count: usize) -> Option<Self> {
        u64::backward_checked(start.bytes(), count).map(Self::from_bytes)
    }

    #[inline]
    fn backward_overflowing(start: Self, count: usize) -> (Self, bool) {
        let (s, o) = u64::backward_overflowing(start.bytes(), count);
        (Self::from_bytes(s), o)
    }

    #[inline]
    fn backward(start: Self, count: usize) -> Self {
        Self::from_bytes(u64::backward(start.bytes(), count))
    }

    #[inline]
    unsafe fn backward_unchecked(start: Self, count: usize) -> Self {
        Self::from_bytes(unsafe { u64::backward_unchecked(start.bytes(), count) })
    }
}

/// Alignment of a type in bytes (always a power of two).
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub struct Align {
    pow2: u8,
}

// This is debug-printed a lot in larger structs, don't waste too much space there
impl fmt::Debug for Align {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Align({} bytes)", self.bytes())
    }
}

#[derive(Clone, Copy)]
pub enum AlignFromBytesError {
    NotPowerOfTwo(u64),
    TooLarge(u64),
    NotWholeNumberOfBytes(u64),
}

impl fmt::Debug for AlignFromBytesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for AlignFromBytesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AlignFromBytesError::NotPowerOfTwo(align) => write!(f, "{align} is not a power of 2"),
            AlignFromBytesError::TooLarge(align) => write!(f, "{align} is too large"),
            AlignFromBytesError::NotWholeNumberOfBytes(bits) => {
                write!(f, "{bits} bits is not a whole number of bytes")
            }
        }
    }
}

impl Align {
    pub const ONE: Align = Align { pow2: 0 };
    pub const TWO: Align = Align { pow2: 1 };
    pub const FOUR: Align = Align { pow2: 2 };
    pub const EIGHT: Align = Align { pow2: 3 };
    pub const SIXTEEN: Align = Align { pow2: 4 };
    // LLVM has a maximal supported alignment of 2^29, we inherit that.
    pub const MAX: Align = Align { pow2: 29 };

    /// Either `1 << (pointer_bits - 1)` or [`Align::MAX`], whichever is smaller.
    #[inline]
    pub fn max_for_target(tdl: &TargetDataLayout) -> Align {
        let pointer_bits = u8::try_from(tdl.pointer_size().bits()).unwrap();
        min(Align { pow2: pointer_bits - 1 }, Align::MAX)
    }

    #[inline]
    pub fn from_bits(bits: u64) -> Result<Align, AlignFromBytesError> {
        Align::from_bytes(
            Size::try_from_bits(bits)
                .ok_or(AlignFromBytesError::NotWholeNumberOfBytes(bits))?
                .bytes(),
        )
    }

    #[inline]
    pub const fn from_bytes(align: u64) -> Result<Align, AlignFromBytesError> {
        #[cold]
        const fn not_power_of_2(align: u64) -> AlignFromBytesError {
            AlignFromBytesError::NotPowerOfTwo(align)
        }

        #[cold]
        const fn too_large(align: u64) -> AlignFromBytesError {
            AlignFromBytesError::TooLarge(align)
        }

        let Some(align) = NonZero::new(align) else {
            // 0 isn't a power of two.
            return Err(not_power_of_2(align));
        };

        let tz = align.trailing_zeros();
        if align.get() != (1 << tz) {
            return Err(not_power_of_2(align.get()));
        }

        let pow2 = tz as u8;
        if pow2 > Self::MAX.pow2 {
            return Err(too_large(align.get()));
        }

        Ok(Align { pow2 })
    }

    #[inline]
    pub const fn bytes(self) -> u64 {
        1 << self.pow2
    }

    #[inline]
    pub fn bytes_usize(self) -> usize {
        self.bytes().try_into().unwrap()
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.bytes() * 8
    }

    #[inline]
    pub fn bits_usize(self) -> usize {
        self.bits().try_into().unwrap()
    }

    /// Obtain the greatest factor of `size` that is an alignment
    /// (the largest power of two the Size is a multiple of).
    ///
    /// Note that all numbers are factors of 0
    #[inline]
    pub fn max_aligned_factor(size: Size) -> Align {
        Align { pow2: size.bytes().trailing_zeros() as u8 }
    }

    /// Reduces Align to an aligned factor of `size`.
    #[inline]
    pub fn restrict_for_offset(self, size: Size) -> Align {
        self.min(Align::max_aligned_factor(size))
    }
}

/// Integers, also used for enum discriminants.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "nightly", derive(Encodable_NoContext, Decodable_NoContext, StableHash))]
pub enum Integer {
    I8,
    I16,
    I32,
    I64,
    I128,
}

impl Integer {
    pub fn int_ty_str(self) -> &'static str {
        use Integer::*;
        match self {
            I8 => "i8",
            I16 => "i16",
            I32 => "i32",
            I64 => "i64",
            I128 => "i128",
        }
    }

    pub fn uint_ty_str(self) -> &'static str {
        use Integer::*;
        match self {
            I8 => "u8",
            I16 => "u16",
            I32 => "u32",
            I64 => "u64",
            I128 => "u128",
        }
    }

    #[cfg(feature = "nightly")]
    pub fn int_ty_sym(self) -> Symbol {
        use Integer::*;
        match self {
            I8 => sym::i8,
            I16 => sym::i16,
            I32 => sym::i32,
            I64 => sym::i64,
            I128 => sym::i128,
        }
    }

    #[inline]
    pub fn size(self) -> Size {
        use Integer::*;
        match self {
            I8 => Size::from_bytes(1),
            I16 => Size::from_bytes(2),
            I32 => Size::from_bytes(4),
            I64 => Size::from_bytes(8),
            I128 => Size::from_bytes(16),
        }
    }

    /// Gets the Integer type from an IntegerType.
    pub fn from_attr<C: HasDataLayout>(cx: &C, ity: IntegerType) -> Integer {
        let dl = cx.data_layout();

        match ity {
            IntegerType::Pointer(_) => dl.ptr_sized_integer(),
            IntegerType::Fixed(x, _) => x,
        }
    }

    pub fn align<C: HasDataLayout>(self, cx: &C) -> Align {
        use Integer::*;
        let dl = cx.data_layout();

        match self {
            I8 => Align::ONE,
            I16 => dl.i16_align,
            I32 => dl.i32_align,
            I64 => dl.i64_align,
            I128 => dl.i128_align,
        }
    }

    /// Returns the largest signed value that can be represented by this Integer.
    #[inline]
    pub fn signed_max(self) -> i128 {
        use Integer::*;
        match self {
            I8 => i8::MAX as i128,
            I16 => i16::MAX as i128,
            I32 => i32::MAX as i128,
            I64 => i64::MAX as i128,
            I128 => i128::MAX,
        }
    }

    /// Returns the smallest signed value that can be represented by this Integer.
    #[inline]
    pub fn signed_min(self) -> i128 {
        use Integer::*;
        match self {
            I8 => i8::MIN as i128,
            I16 => i16::MIN as i128,
            I32 => i32::MIN as i128,
            I64 => i64::MIN as i128,
            I128 => i128::MIN,
        }
    }

    /// Finds the smallest Integer type which can represent the signed value.
    #[inline]
    pub fn fit_signed(x: i128) -> Integer {
        use Integer::*;
        match x {
            -0x0000_0000_0000_0080..=0x0000_0000_0000_007f => I8,
            -0x0000_0000_0000_8000..=0x0000_0000_0000_7fff => I16,
            -0x0000_0000_8000_0000..=0x0000_0000_7fff_ffff => I32,
            -0x8000_0000_0000_0000..=0x7fff_ffff_ffff_ffff => I64,
            _ => I128,
        }
    }

    /// Finds the smallest Integer type which can represent the unsigned value.
    #[inline]
    pub fn fit_unsigned(x: u128) -> Integer {
        use Integer::*;
        match x {
            0..=0x0000_0000_0000_00ff => I8,
            0..=0x0000_0000_0000_ffff => I16,
            0..=0x0000_0000_ffff_ffff => I32,
            0..=0xffff_ffff_ffff_ffff => I64,
            _ => I128,
        }
    }

    /// Finds the smallest integer with the given alignment.
    pub fn for_align<C: HasDataLayout>(cx: &C, wanted: Align) -> Option<Integer> {
        use Integer::*;
        let dl = cx.data_layout();

        [I8, I16, I32, I64, I128].into_iter().find(|&candidate| {
            wanted == candidate.align(dl) && wanted.bytes() == candidate.size().bytes()
        })
    }

    /// Find the largest integer with the given alignment or less.
    pub fn approximate_align<C: HasDataLayout>(cx: &C, wanted: Align) -> Integer {
        use Integer::*;
        let dl = cx.data_layout();

        // FIXME(eddyb) maybe include I128 in the future, when it works everywhere.
        for candidate in [I64, I32, I16] {
            if wanted >= candidate.align(dl) && wanted.bytes() >= candidate.size().bytes() {
                return candidate;
            }
        }
        I8
    }

    // FIXME(eddyb) consolidate this and other methods that find the appropriate
    // `Integer` given some requirements.
    #[inline]
    pub fn from_size(size: Size) -> Result<Self, String> {
        match size.bits() {
            8 => Ok(Integer::I8),
            16 => Ok(Integer::I16),
            32 => Ok(Integer::I32),
            64 => Ok(Integer::I64),
            128 => Ok(Integer::I128),
            _ => Err(format!("rust does not support integers with {} bits", size.bits())),
        }
    }
}

/// Floating-point types.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum Float {
    F16,
    /// `f16b`. This is not a builtin type in Rust (it is exposed as a lang item),
    /// but it is a builtin type in LLVM so needs to be explicitly represented
    /// in the backend.
    F16B,
    F32,
    F64,
    /// `x87_f80`. This is not a builtin type in Rust (it is exposed as a lang item),
    /// but it is a builtin type in LLVM so needs to be explicitly represented
    /// in the backend.
    ///
    /// Here we define the 80-bit scalar value that corresponds to the `x87_f80_raw` lang item.
    /// In `core::arch::{x86, x86_64}` this type is wrapped by the `x87_f80` lang item that adds
    /// the proper alignment and bumps the size to either 12 or 16 bytes depending on the target.
    ///
    /// Only used on x86 and x86_64 targets.
    X87F80,
    F128,
    /// `ppcf128`. This is not a builtin type in Rust (it is exposed as a lang item),
    /// but it is a builtin type in LLVM so needs to be explicitly represented
    /// in the backend.
    ///
    /// Only used on powerpc and powerpc64 targets.
    PpcF128,
}

impl Float {
    pub fn size(self) -> Size {
        use Float::*;

        match self {
            F16 => Size::from_bits(16),
            F16B => Size::from_bits(16),
            F32 => Size::from_bits(32),
            F64 => Size::from_bits(64),
            X87F80 => Size::from_bits(80),
            F128 => Size::from_bits(128),
            PpcF128 => Size::from_bits(128),
        }
    }

    pub fn align<C: HasDataLayout>(self, cx: &C) -> Align {
        use Float::*;
        let dl = cx.data_layout();

        match self {
            F16 | F16B => dl.f16_align,
            F32 => dl.f32_align,
            F64 => dl.f64_align,
            // Use an alignment of 1 for x87_f80_raw,
            // so that its size really is 80 bits in memory.
            X87F80 => Align::ONE,
            F128 => dl.f128_align,
            PpcF128 => dl.f128_align,
        }
    }

    pub fn ty_str(self) -> &'static str {
        use Float::*;

        match self {
            F16 => "f16",
            F16B => "f16b",
            F32 => "f32",
            F64 => "f64",
            X87F80 => "x87_f80",
            F128 => "f128",
            PpcF128 => "ppcf128",
        }
    }

    pub fn is_ieee(self) -> bool {
        use Float::*;

        match self {
            F16 | F32 | F64 | F128 => true,
            F16B | X87F80 | PpcF128 => false,
        }
    }
}

/// Numeric primitives.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum Numeric {
    Int(Integer, Signedness),
    Float(Float),
}

impl Numeric {
    pub fn size(self) -> Size {
        match self {
            Numeric::Int(integer, _) => integer.size(),
            Numeric::Float(float) => float.size(),
        }
    }

    pub fn reg_kind(self) -> RegKind {
        match self {
            Numeric::Int(_, _) => RegKind::Integer,
            Numeric::Float(Float::PpcF128) => RegKind::PpcF128,
            Numeric::Float(
                Float::F16 | Float::F16B | Float::F32 | Float::F64 | Float::X87F80 | Float::F128,
            ) => RegKind::Float,
        }
    }
}

/// Fundamental unit of memory access and layout.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum Primitive {
    Bool,
    /// One would think we would not care about signedness this low down,
    /// but some ABIs are described in terms of C types and ISAs where the
    /// integer arithmetic is done on {sign,zero}-extended registers, e.g.
    /// a negative integer passed by zero-extension will appear positive in
    /// the callee, and most operations on it will produce the wrong values.
    Int(Integer, Signedness),
    Float(Float),
    Pointer(AddressSpace),
}

/// Common cases for convenience
impl Primitive {
    pub const I8: Self = Primitive::Int(Integer::I8, Signedness::Signed);
    pub const I16: Self = Primitive::Int(Integer::I16, Signedness::Signed);
    pub const I32: Self = Primitive::Int(Integer::I32, Signedness::Signed);
    pub const I64: Self = Primitive::Int(Integer::I64, Signedness::Signed);

    pub const U8: Self = Primitive::Int(Integer::I8, Signedness::Unsigned);
    pub const U16: Self = Primitive::Int(Integer::I16, Signedness::Unsigned);
    pub const U32: Self = Primitive::Int(Integer::I32, Signedness::Unsigned);
    pub const U64: Self = Primitive::Int(Integer::I64, Signedness::Unsigned);

    pub const F32: Self = Primitive::Float(Float::F32);
    pub const F64: Self = Primitive::Float(Float::F64);
}

impl fmt::Debug for Primitive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match *self {
            Primitive::Bool => "bool",
            Primitive::Int(integer, Signedness::Signed) => integer.int_ty_str(),
            Primitive::Int(integer, Signedness::Unsigned) => integer.uint_ty_str(),
            Primitive::Float(float) => float.ty_str(),
            Primitive::Pointer(addr_space) => {
                if addr_space == AddressSpace::ZERO {
                    "pointer"
                } else {
                    return write!(f, "pointer({addr_space:?})");
                }
            }
        };
        f.write_str(name)
    }
}

impl Primitive {
    pub fn size<C: HasDataLayout>(self, cx: &C) -> Size {
        use Primitive::*;

        match self {
            Bool => Size::from_bytes(1),
            Int(i, _) => i.size(),
            Float(f) => f.size(),
            Pointer(a) => cx.data_layout().pointer_size_in(a),
        }
    }

    /// The *platform-specific* ABI alignment of this primitive.
    ///
    /// This is the type alignment for the corresponding built-in.
    /// In other contexts it might have different alignment.
    pub fn default_align<C: HasDataLayout>(self, cx: &C) -> Align {
        use Primitive::*;
        let dl = cx.data_layout();

        match self {
            Bool => Align::ONE,
            Int(i, _) => i.align(dl),
            Float(f) => f.align(dl),
            Pointer(a) => dl.pointer_align_in(a),
        }
    }
}

/// Information about one scalar component of a Rust type.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum Scalar {
    Initialized {
        value: Primitive,

        // FIXME(eddyb) always use the shortest range, e.g., by finding
        // the largest space between two consecutive valid values and
        // taking everything else as the (shortest) valid range.
        valid_range: WrappingRange,
    },
    Union {
        /// Even for unions, we need to use the correct registers for the kind of
        /// values inside the union, so we keep the `Primitive` type around. We
        /// also use it to compute the size of the scalar.
        /// However, unions never have niches and even allow undef,
        /// so there is no `valid_range`.
        value: Primitive,
    },
}

impl fmt::Debug for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::Initialized { value, valid_range } => {
                let (size, signedness) = match *value {
                    Primitive::Bool => (Size::from_bytes(1), Signedness::Unsigned),
                    Primitive::Int(integer, signedness) => (integer.size(), signedness),
                    Primitive::Float(float) => (float.size(), Signedness::Unsigned),
                    Primitive::Pointer(_) => (Size::from_bits(128), Signedness::Unsigned),
                };
                write!(f, "{value:?} is {:?}", valid_range.debug_as(size, signedness))
            }
            Scalar::Union { value } => {
                write!(f, "union {value:?}")
            }
        }
    }
}

impl Scalar {
    #[inline]
    pub fn is_bool(&self) -> bool {
        matches!(self, Scalar::Initialized { value: Primitive::Bool, valid_range: _ })
    }

    /// Get the primitive representation of this type, ignoring the valid range and whether the
    /// value is allowed to be undefined (due to being a union).
    pub fn primitive(&self) -> Primitive {
        match *self {
            Scalar::Initialized { value, .. } | Scalar::Union { value } => value,
        }
    }

    /// The *platform-specific* ABI alignment of this scalar.
    ///
    /// This is the type alignment for the corresponding built-in.
    /// This is *not* necessarily the correct alignment for a type that has this `BackendRepr::Scalar`!
    pub fn default_align(self, cx: &impl HasDataLayout) -> Align {
        self.primitive().default_align(cx)
    }

    pub fn size(self, cx: &impl HasDataLayout) -> Size {
        self.primitive().size(cx)
    }

    #[inline]
    pub fn to_union(&self) -> Self {
        let value = match self.primitive() {
            // Once validity is discarded, a bool occupies an unrestricted byte.
            Primitive::Bool => Primitive::U8,
            primitive => primitive,
        };
        Self::Union { value }
    }

    #[inline]
    pub fn valid_range(&self, cx: &impl HasDataLayout) -> WrappingRange {
        match *self {
            Scalar::Initialized { valid_range, .. } => valid_range,
            Scalar::Union { value } => WrappingRange::full(value.size(cx)),
        }
    }

    #[inline]
    /// Allows the caller to mutate the valid range. This operation will panic if attempted on a
    /// union.
    pub fn valid_range_mut(&mut self) -> &mut WrappingRange {
        match self {
            Scalar::Initialized { valid_range, .. } => valid_range,
            Scalar::Union { .. } => panic!("cannot change the valid range of a union"),
        }
    }

    /// Returns `true` if all possible numbers are valid, i.e `valid_range` covers the whole
    /// layout.
    #[inline]
    pub fn is_always_valid<C: HasDataLayout>(&self, cx: &C) -> bool {
        match *self {
            Scalar::Initialized { valid_range, .. } => valid_range.is_full_for(self.size(cx)),
            Scalar::Union { .. } => true,
        }
    }

    /// Returns `true` if this type can be left uninit.
    #[inline]
    pub fn is_uninit_valid(&self) -> bool {
        match *self {
            Scalar::Initialized { .. } => false,
            Scalar::Union { .. } => true,
        }
    }

    /// Returns the signedness of an integer scalar, [`Signedness::Unsigned`] otherwise.
    #[inline]
    pub fn signedness(self) -> Signedness {
        match self.primitive() {
            Primitive::Int(_, signedness) => signedness,
            _ => Signedness::Unsigned,
        }
    }
}

// NOTE: This struct is generic over the FieldIdx for rust-analyzer usage.
/// Describes how the fields of a type are located in memory.
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum FieldsShape<FieldIdx: Idx> {
    /// Scalar primitives and `!`, which never have fields.
    Primitive,

    /// All fields start at no offset. The `usize` is the field count.
    Union(NonZero<usize>),

    /// Array/vector-like placement, with all fields of identical types.
    Array { stride: Size, count: u64 },

    /// Struct-like placement, with precomputed offsets.
    ///
    /// Fields are guaranteed to not overlap, but note that gaps
    /// before, between and after all the fields are NOT always
    /// padding, and as such their contents may not be discarded.
    /// For example, enum variants leave a gap at the start,
    /// where the discriminant field in the enum layout goes.
    Arbitrary {
        /// Offsets for the first byte of each field,
        /// ordered to match the source definition order.
        /// This vector does not go in increasing order.
        // FIXME(eddyb) use small vector optimization for the common case.
        offsets: IndexVec<FieldIdx, Size>,

        /// Maps memory order field indices to source order indices,
        /// depending on how the fields were reordered (if at all).
        /// This is a permutation, with both the source order and the
        /// memory order using the same (0..n) index ranges.
        ///
        // FIXME(eddyb) build a better abstraction for permutations, if possible.
        // FIXME(camlorn) also consider small vector optimization here.
        in_memory_order: IndexVec<u32, FieldIdx>,
    },
}

impl<FieldIdx: Idx> FieldsShape<FieldIdx> {
    #[inline]
    pub fn count(&self) -> usize {
        match *self {
            FieldsShape::Primitive => 0,
            FieldsShape::Union(count) => count.get(),
            FieldsShape::Array { count, .. } => count.try_into().unwrap(),
            FieldsShape::Arbitrary { ref offsets, .. } => offsets.len(),
        }
    }

    #[inline]
    pub fn offset(&self, i: usize) -> Size {
        match *self {
            FieldsShape::Primitive => {
                unreachable!("FieldsShape::offset: `Primitive`s have no fields")
            }
            FieldsShape::Union(count) => {
                assert!(i < count.get(), "tried to access field {i} of union with {count} fields");
                Size::ZERO
            }
            FieldsShape::Array { stride, count } => {
                let i = u64::try_from(i).unwrap();
                assert!(i < count, "tried to access field {i} of array with {count} fields");
                stride * i
            }
            FieldsShape::Arbitrary { ref offsets, .. } => offsets[FieldIdx::new(i)],
        }
    }

    /// Gets source indices of the fields by increasing offsets.
    #[inline]
    pub fn index_by_increasing_offset(&self) -> impl ExactSizeIterator<Item = usize> {
        // Primitives don't really have fields in the way that structs do,
        // but having this return an empty iterator for them is unhelpful
        // since that makes them look kinda like ZSTs, which they're not.
        let pseudofield_count = if let FieldsShape::Primitive = self { 1 } else { self.count() };

        (0..pseudofield_count).map(move |i| match self {
            FieldsShape::Primitive | FieldsShape::Union(_) | FieldsShape::Array { .. } => i,
            FieldsShape::Arbitrary { in_memory_order, .. } => in_memory_order[i as u32].index(),
        })
    }
}

/// An identifier that specifies the address space that some operation
/// should operate on. Special address spaces have an effect on code generation,
/// depending on the target and the address spaces it implements.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub struct AddressSpace(pub u32);

impl AddressSpace {
    /// LLVM's `0` address space.
    pub const ZERO: Self = AddressSpace(0);
    /// The address space for constant memory on nvptx and amdgpu.
    /// This address space is used e.g. for kernel arguments that are constant throughout the
    /// execution.
    pub const GPU_CONSTANT: Self = AddressSpace(4);
    /// The address space for workgroup memory on nvptx and amdgpu.
    /// See e.g. the `gpu_launch_sized_workgroup_mem` intrinsic for details.
    pub const GPU_WORKGROUP: Self = AddressSpace(3);
}

/// How many scalable vectors are in a `BackendRepr::ScalableVector`?
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub struct NumScalableVectors(pub u8);

impl NumScalableVectors {
    /// Returns a `NumScalableVector` for a non-tuple scalable vector (e.g. a single vector).
    pub fn for_non_tuple() -> Self {
        NumScalableVectors(1)
    }

    /// Returns `NumScalableVectors` for values of two through eight, which are a valid number of
    /// fields for a tuple of scalable vectors to have. `1` is a valid value of `NumScalableVectors`
    /// but not for a tuple which would have a field count.
    pub fn from_field_count(count: usize) -> Option<Self> {
        match count {
            2..=8 => Some(NumScalableVectors(count as u8)),
            _ => None,
        }
    }
}

#[cfg(feature = "nightly")]
impl IntoDiagArg for NumScalableVectors {
    fn full_string(self) -> DiagArgValue {
        DiagArgValue::Str(std::borrow::Cow::Borrowed(match self.0 {
            0 => panic!("`NumScalableVectors(0)` is illformed"),
            1 => "one",
            2 => "two",
            3 => "three",
            4 => "four",
            5 => "five",
            6 => "six",
            7 => "seven",
            8 => "eight",
            _ => panic!("`NumScalableVectors(N)` for N>8 is illformed"),
        }))
    }
}

/// The way we represent values to the backend
///
/// Previously this was conflated with the "ABI" a type is given, as in the platform-specific ABI.
/// In reality, this implies little about that, but is mostly used to describe the syntactic form
/// emitted for the backend, as most backends handle SSA values and blobs of memory differently.
/// The psABI may need consideration in doing so, but this enum does not constitute a promise for
/// how the value will be lowered to the calling convention, in itself.
///
/// Generally, a codegen backend will prefer to handle smaller values as a scalar or short vector,
/// and larger values will usually prefer to be represented as memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum BackendRepr {
    Scalar(Scalar),
    /// The data contained in this type can be entirely represented by two scalars.
    /// The two scalars are listed in *memory* order, so `a` is at offset zero
    /// and `b` is at non-zero offset `b_offset`.
    /// These need not be `FieldIdx(0)` and `FieldIdx(1)`.
    ///
    /// As of June 2026 the `b_offset` is always the size of the `a`
    /// scalar rounded up to the platform alignment of the `b` scalar.
    /// That may soon change, however; see MCP#1007.
    ScalarPair {
        a: Scalar,
        b: Scalar,
        b_offset: Size,
    },
    SimdScalableVector {
        element: Scalar,
        count: BackendLaneCount,
        number_of_vectors: NumScalableVectors,
    },
    SimdVector {
        element: Scalar,
        count: BackendLaneCount,
    },
    // FIXME: I sometimes use memory, sometimes use an IR aggregate!
    Memory {
        /// If true, the size is exact, otherwise it's only a lower bound.
        sized: bool,
    },
}

impl BackendRepr {
    /// Returns `true` if the layout corresponds to an unsized type.
    #[inline]
    pub fn is_unsized(&self) -> bool {
        match *self {
            BackendRepr::Scalar(_)
            | BackendRepr::ScalarPair { .. }
            // FIXME(rustc_scalable_vector): Scalable vectors are `Sized` while the
            // `sized_hierarchy` feature is not yet fully implemented. After `sized_hierarchy` is
            // fully implemented, scalable vectors will remain `Sized`, they just won't be
            // `const Sized` - whether `is_unsized` continues to return `false` at that point will
            // need to be revisited and will depend on what `is_unsized` is used for.
            | BackendRepr::SimdScalableVector { .. }
            | BackendRepr::SimdVector { .. } => false,
            BackendRepr::Memory { sized } => !sized,
        }
    }

    #[inline]
    pub fn is_sized(&self) -> bool {
        !self.is_unsized()
    }

    /// Returns the signedness of an integer scalar, [`Signedness::Unsigned`] otherwise.
    /// Sanity check: panics if this is not a scalar type (see PR #70189).
    #[inline]
    pub fn signedness(self) -> Signedness {
        match self {
            BackendRepr::Scalar(scal) => scal.signedness(),
            _ => panic!("`signedness` on non-scalar ABI {self:?}"),
        }
    }

    /// Returns `true` if this is specifically a [`Self::Scalar`] type.
    ///
    /// This excludes SIMD types.
    #[inline]
    pub fn is_scalar(&self) -> bool {
        matches!(*self, BackendRepr::Scalar(_))
    }

    /// Returns `true` if this is a scalar type or SIMD type.
    #[inline]
    pub fn is_scalar_or_simd(&self) -> bool {
        matches!(
            *self,
            BackendRepr::Scalar(_)
                | BackendRepr::SimdVector { .. }
                | BackendRepr::SimdScalableVector { .. }
        )
    }

    /// Returns `true` if this is a bool
    #[inline]
    pub fn is_bool(&self) -> bool {
        matches!(*self, BackendRepr::Scalar(s) if s.is_bool())
    }

    /// The psABI alignment for a `Scalar` or `ScalarPair`
    ///
    /// `None` for other variants.
    ///
    /// It's unclear whether this is a meaningful operation, and MCP#1007 proposes changes.
    /// You should generally be using the alignment of the place or the type,
    /// not calculating something from the `Scalar`s.
    pub fn scalar_platform_align<C: HasDataLayout>(&self, cx: &C) -> Option<Align> {
        match *self {
            BackendRepr::Scalar(s) => Some(s.default_align(cx)),
            BackendRepr::ScalarPair { a: s1, b: s2, b_offset: _ } => {
                Some(s1.default_align(cx).max(s2.default_align(cx)))
            }
            // The align of a Vector can vary in surprising ways
            BackendRepr::SimdVector { .. }
            | BackendRepr::Memory { .. }
            | BackendRepr::SimdScalableVector { .. } => None,
        }
    }

    /// The psABI size for a `Scalar` or `ScalarPair`
    ///
    /// `None` for other variants
    pub fn scalar_size<C: HasDataLayout>(&self, cx: &C) -> Option<Size> {
        match *self {
            // No padding in scalars.
            BackendRepr::Scalar(s) => Some(s.size(cx)),
            // May have some padding between the pair.
            BackendRepr::ScalarPair { a: _, b: s2, b_offset: field2_offset } => {
                let size = (field2_offset + s2.size(cx)).align_to(
                    self.scalar_platform_align(cx)
                        // We absolutely must have an answer here or everything is FUBAR.
                        .unwrap(),
                );
                Some(size)
            }
            // The size of a Vector can vary in surprising ways
            BackendRepr::SimdVector { .. }
            | BackendRepr::Memory { .. }
            | BackendRepr::SimdScalableVector { .. } => None,
        }
    }

    /// Discard validity range information and allow undef.
    pub fn to_union(&self) -> Self {
        match *self {
            BackendRepr::Scalar(s) => BackendRepr::Scalar(s.to_union()),
            BackendRepr::ScalarPair { a: s1, b: s2, b_offset } => {
                BackendRepr::ScalarPair { a: s1.to_union(), b: s2.to_union(), b_offset }
            }
            BackendRepr::SimdVector { element, count } => {
                BackendRepr::SimdVector { element: element.to_union(), count }
            }
            BackendRepr::Memory { .. } => BackendRepr::Memory { sized: true },
            BackendRepr::SimdScalableVector { element, count, number_of_vectors } => {
                BackendRepr::SimdScalableVector {
                    element: element.to_union(),
                    count,
                    number_of_vectors,
                }
            }
        }
    }

    pub fn eq_up_to_validity(&self, other: &Self) -> bool {
        match (self, other) {
            // Scalar, Vector, ScalarPair have `Scalar` in them where we ignore validity ranges.
            // We do *not* ignore the sign since it matters for some ABIs (e.g. s390x).
            (BackendRepr::Scalar(l), BackendRepr::Scalar(r)) => l.primitive() == r.primitive(),
            (
                BackendRepr::SimdVector { element: element_l, count: count_l },
                BackendRepr::SimdVector { element: element_r, count: count_r },
            ) => element_l.primitive() == element_r.primitive() && count_l == count_r,
            (
                BackendRepr::ScalarPair { a: l1, b: l2, b_offset: l_offset },
                BackendRepr::ScalarPair { a: r1, b: r2, b_offset: r_offset },
            ) => {
                l1.primitive() == r1.primitive()
                    && l2.primitive() == r2.primitive()
                    && l_offset == r_offset
            }
            // Everything else must be strictly identical.
            _ => self == other,
        }
    }
}

/// Describes the variants of a type.
// NOTE: This struct is generic over the FieldIdx and VariantIdx for rust-analyzer usage.
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum Variants<FieldIdx: Idx, VariantIdx: Idx> {
    /// The type has no valid variants. Must be uninhabited.
    ///
    /// This is the case for:
    /// 1. enums with no inhabited variants
    /// 2. the never type
    Empty,

    /// The type has a single valid variant. Such types are called "univariant".
    ///
    /// This is the case for:
    /// 1. enums with a single inhabited variant, aka. "univariant enums"
    /// 2. structs, unions, and non-ADTs (except coroutines; see below),
    ///    as those can't have multiple variants
    Single {
        /// - for case 1, this is the index of the inhabited variant
        /// - for case 2, this is always `0` (a dummy value)
        index: VariantIdx,
    },

    /// The type has multiple valid variants.
    ///
    /// This is the case for:
    /// 1. enums with multiple inhabited variants
    /// 2. coroutines
    ///
    /// Each variant comes with a *discriminant* (usually the same as the
    /// variant index but the user can assign explicit discriminant values).
    /// That discriminant is encoded as a *tag* on the machine. The layout of
    /// each variant is a struct, and they all have space reserved for the tag.
    /// For enums, the tag is the sole field of the layout.
    Multiple {
        tag: Scalar,
        tag_encoding: TagEncoding<VariantIdx>,
        tag_field: FieldIdx,
        variants: IndexVec<VariantIdx, VariantLayout<FieldIdx>>,
    },
}

// NOTE: This struct is generic over the VariantIdx for rust-analyzer usage.
#[derive(PartialEq, Eq, Hash, Copy, Clone, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub enum TagEncoding<VariantIdx: Idx> {
    /// The tag directly stores the discriminant, but possibly with a smaller layout
    /// (so converting the tag to the discriminant can require sign extension).
    Direct,

    /// Niche (values invalid for a type) encoding the discriminant.
    /// Note that for this encoding, the discriminant and variant index of each variant coincide!
    /// This invariant is codified as part of [`layout_sanity_check`](../rustc_ty_utils/layout/invariant/fn.layout_sanity_check.html).
    ///
    /// The variant `untagged_variant` contains a niche at an arbitrary
    /// offset (field [`Variants::Multiple::tag_field`] of the enum).
    /// For a variant with variant index `i`, such that `i != untagged_variant`,
    /// the tag is set to `(i - niche_variants.start).wrapping_add(niche_start)`
    /// (this is wrapping arithmetic using the type of the niche field, cf. the
    /// [`tag_for_variant`](../rustc_const_eval/interpret/struct.InterpCx.html#method.tag_for_variant)
    /// query implementation).
    /// To recover the variant index `i` from a `tag`, the above formula has to be reversed,
    /// i.e. `i = tag.wrapping_sub(niche_start) + niche_variants.start`. If `i` ends up outside
    /// `niche_variants`, the tag must have encoded the `untagged_variant`.
    ///
    /// For example, `Option<(usize, &T)>`  is represented such that the tag for
    /// `None` is the null pointer in the second tuple field, and
    /// `Some` is the identity function (with a non-null reference)
    /// and has no additional tag, i.e. the reference being non-null uniquely identifies this variant.
    ///
    /// Other variants that are not `untagged_variant` and that are outside the `niche_variants`
    /// range cannot be represented; they must be uninhabited.
    /// Nonetheless, uninhabited variants can also fall into the range of `niche_variants`.
    Niche {
        untagged_variant: VariantIdx,
        /// This range *may* contain `untagged_variant` or uninhabited variants;
        /// these are then just "dead values" and not used to encode anything.
        niche_variants: RangeInclusive<VariantIdx>,
        /// This is inbounds of the type of the niche field
        /// (not sign-extended, i.e., all bits beyond the niche field size are 0).
        niche_start: u128,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub struct Niche {
    pub offset: Size,
    pub value: Primitive,
    pub valid_range: WrappingRange,
}

impl Niche {
    pub fn from_scalar<C: HasDataLayout>(cx: &C, offset: Size, scalar: Scalar) -> Option<Self> {
        let Scalar::Initialized { value, valid_range } = scalar else { return None };
        let niche = Niche { offset, value, valid_range };
        if niche.available(cx) > 0 { Some(niche) } else { None }
    }

    pub fn available<C: HasDataLayout>(&self, cx: &C) -> u128 {
        let Self { value, valid_range, offset: _ } = *self;
        let size = value.size(cx);
        assert!(size.bits() <= 128);

        // Find out how many values are outside the valid range.
        valid_range.count_unused(size)
    }

    /// Claim `count` currently-unused values from `self.valid_range` to represent
    /// additional variants without needing to add an additional tag field.
    ///
    /// Those must be exactly before or after the existing range. Returns the
    /// *first* of those newly claimed values (which is thus either `end + 1` or
    /// `start - count`, with appropriate wrapping) along with the updated `Scalar`
    /// for the tag field (a same-size `Primitive` but with an updated range).
    ///
    /// Returns `None` if that's not possible.
    ///
    /// Panics if `count == 0`; if you don't need to reserve anything don't call this.
    pub fn reserve<C: HasDataLayout>(&self, cx: &C, count: u128) -> Option<(u128, Scalar)> {
        assert!(count > 0);

        let Self { value, valid_range: v, offset: _ } = *self;

        // Make sure we never return something like `bool is 0..10`.
        let value = if value == Primitive::Bool { Primitive::U8 } else { value };

        let size = value.size(cx);
        assert!(size.bits() <= 128);
        let max_value = size.unsigned_int_max();
        let signed_max = size.signed_int_max().cast_unsigned();

        let available = v.count_unused(size);
        if count > available {
            return None;
        }

        // These are the two places we can put the new values; the rest of the
        // method is dedicated to picking which of these strategies to use.
        let move_start = || {
            let first_new = v.start.wrapping_sub(count) & max_value;
            let valid_range = WrappingRange { start: first_new, ..v };
            Some((first_new, Scalar::Initialized { value, valid_range }))
        };
        let move_end = || {
            let first_new = v.end.wrapping_add(1) & max_value;
            let end = v.end.wrapping_add(count) & max_value;
            let valid_range = WrappingRange { end, ..v };
            Some((first_new, Scalar::Initialized { value, valid_range }))
        };

        // If only the *exact* space needed is available, both strategies pick the same place.
        // This is common for things like `Option<NonZero<_>>` or `Option<OwnedFd>`.
        //
        // Notably, this currently (2026-08) covers all the *guaranteed* cases, as those all
        // have `count == 1` and `available == 1`. (That may change in the future with
        // things like size & alignment niches for references, however.)
        if count == available {
            // While they're the same place, to help make things more readable for humans
            // we attempt to pick the approach that will give the canonical full range and
            // thus show as `T is ..` in the debug print for the scalar.
            // Note that we intentionally do *not* just return `WrappingRange::full` always.
            // If it came in as `(..=3) | (5..)`, downstream consumers might be only be handling
            // `(..=4) | (5..)` and `(..=3) | (4..)`, not other ways of specifying the same range.
            return if v.start == 0 { move_end() } else { move_start() };
        }

        // Our goal when picking whether to put the new values before or after the existing ones
        // is to end up with things that will be convenient for codegen later on common platforms.
        //
        // In particular:
        // - We prioritize `None`-like cases, ideally letting it be encoded as zero.
        // - If zero is unavailable, we prefer cheap predicates like sign checks.
        // - Otherwise we use small values as typically easier to materialize.

        // If zero isn't used already, we want to save it for a `count == 1` case like `None`.
        // When reserving multiple niches, we thus try to get *closer* to zero in hopes that
        // this type will be wrapped in an Option later and we'll have zero available.
        // It's ok to claim zero here, though, if a later niche will still have an efficient
        // test via `slt 0` or `sgt 0`. If the current range is `2..=5` and we need 2 more,
        // for example, better to return `0..=5` and use `-1` for a later None than to return
        // `2..=7` now and end up using `1` for the None later.
        if count > 1 && !v.contains(0) {
            let space_before_start = v.start;
            let slack_before_start = if let Some(left) = space_before_start.checked_sub(count) {
                (left > 0 || v.end <= signed_max).then_some(left)
            } else {
                None
            };

            let space_after_end = (max_value - v.end).saturating_add(1);
            let slack_after_end = if let Some(left) = space_after_end.checked_sub(count) {
                (left > 0 || v.start > signed_max).then_some(left)
            } else {
                None
            };

            if slack_before_start.is_some() || slack_after_end.is_some() {
                // Smaller in Option would prefer the None, but in Result it prefers the Ok.
                return if slack_before_start.ok_or(()) <= slack_after_end.ok_or(()) {
                    move_start()
                } else {
                    move_end()
                };
            }
        }

        // `0..=0` is a strange niche. We want one more to give `0..=1`, to match `bool`, but
        // the default behaviour below for "symmetric around zero" would give `-1..=0` instead.
        // Plus `0..=count` just looks nicer than `-count..=0` when seeing the scalar.
        if let WrappingRange { start: 0, end: 0 } = v {
            return move_end();
        }

        // Pick whichever side is *smaller in magnitude*.
        //
        // For `count == 1`, that naturally hits the various properties we'd like:
        // - if `0` is available, it's obviously the smallest in magnitude.
        // - if `0` isn't available, picking something small means
        //   - We'll pick `-1` for `Option<char>::None`, which is easier to test
        //     (can just use `slt 0`) than 0x11_0000 and matches Clang's `WEOF`.
        //   - If we need a constant, a small one is more likely to be doable
        //     with smaller code size on architectures like x64 which have load
        //     immediate instructions of different widths.
        //
        // And if `count > 1` we're out of good options, so this one is tolerable.
        let abs_before_start = size.sign_extend(v.start.wrapping_sub(1)).unsigned_abs();
        let abs_after_end = size.sign_extend(v.end.wrapping_add(1)).unsigned_abs();
        // If we have something like `-127..=127` in `i16`, we'd rather pick `-128`
        // for the tie to end up at `i8`'s range. (Said otherwise, there are more
        // negatives than positives in twos complement, so negative wins in ties.)
        if abs_before_start <= abs_after_end { move_start() } else { move_end() }
    }
}

/// Whether niche optimizations should be performed during layout calculation.
///
/// [`UnsafeCell`] and [`UnsafePinned`] both disable niche optimizations.
///
/// [`UnsafeCell`]: std::cell::UnsafeCell
/// [`UnsafePinned`]: std::pin::UnsafePinned
#[derive(PartialEq, Eq, Clone, Copy)]
pub enum NicheOptimizations {
    Enabled,
    Disabled,
}

// NOTE: This struct is generic over the FieldIdx and VariantIdx for rust-analyzer usage.
#[derive(PartialEq, Eq, Hash, Clone)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub struct LayoutData<FieldIdx: Idx, VariantIdx: Idx> {
    /// Says where the fields are located within the layout.
    pub fields: FieldsShape<FieldIdx>,

    /// Encodes information about multi-variant layouts.
    /// Even with `Multiple` variants, a layout still has its own fields! Those are then
    /// shared between all variants. One of them will be the discriminant,
    /// but e.g. coroutines can have more.
    ///
    /// To access all fields of this layout, both `fields` and the fields of the active variant
    /// must be taken into account.
    pub variants: Variants<FieldIdx, VariantIdx>,

    /// The `backend_repr` defines how this data will be represented to the codegen backend,
    /// and encodes value restrictions via `valid_range`.
    ///
    /// Note that this is entirely orthogonal to the recursive structure defined by
    /// `variants` and `fields`; for example, `ManuallyDrop<Result<isize, isize>>` has
    /// `IrForm::ScalarPair`! So, even with non-`Memory` `backend_repr`, `fields` and `variants`
    /// have to be taken into account to find all fields of this layout.
    pub backend_repr: BackendRepr,

    /// The leaf scalar with the largest number of invalid values
    /// (i.e. outside of its `valid_range`), if it exists.
    pub largest_niche: Option<Niche>,
    /// Is this type known to be uninhabted?
    ///
    /// This is separate from BackendRepr because uninhabited return types can affect ABI,
    /// especially in the case of by-pointer struct returns, which allocate stack even when unused.
    pub uninhabited: bool,

    pub align: Align,
    pub size: Size,

    /// The largest alignment explicitly requested with `repr(align)` on this type or any field.
    /// Only used on i686-windows, where the argument passing ABI is different when alignment is
    /// requested, even if the requested alignment is equal to the natural alignment.
    pub max_repr_align: Option<Align>,

    /// The alignment the type would have, ignoring any `repr(align)` but including `repr(packed)`.
    /// Only used on aarch64-linux and arm, where the argument passing ABI ignores the requested
    /// alignment in some cases.
    pub unadjusted_abi_align: Align,

    /// Whether this type is a 1-ZST that is not `repr(C)`, or a `repr(transparent)` wrapper around
    /// such, or an array of such.
    /// This matters because we must follow the C ABI for non-trivial ZSTs.
    /// Some C ABIs pass `repr(C)` ZSTs by pointer, but `repr(Rust)` ZSTs should always be ignored.
    /// This is `true` iff a type has trivial ABI as described in the [function ABI docs].
    ///
    /// [function ABI docs]: https://doc.rust-lang.org/nightly/std/primitive.fn.html#abi-compatibility
    pub trivial_abi: bool,

    /// The randomization seed based on this type's own repr and its fields.
    ///
    /// Since randomization is toggled on a per-crate basis even crates that do not have randomization
    /// enabled should still calculate a seed so that downstream uses can use it to distinguish different
    /// types.
    ///
    /// For every T and U for which we do not guarantee that a repr(Rust) `Foo<T>` can be coerced or
    /// transmuted to `Foo<U>` we aim to create probalistically distinct seeds so that Foo can choose
    /// to reorder its fields based on that information. The current implementation is a conservative
    /// approximation of this goal.
    pub randomization_seed: Hash64,
}

impl<FieldIdx: Idx, VariantIdx: Idx> LayoutData<FieldIdx, VariantIdx> {
    /// Returns `true` if this is an aggregate type (including a ScalarPair!)
    pub fn is_aggregate(&self) -> bool {
        match self.backend_repr {
            BackendRepr::Scalar(_)
            | BackendRepr::SimdVector { .. }
            | BackendRepr::SimdScalableVector { .. } => false,
            BackendRepr::ScalarPair { .. } | BackendRepr::Memory { .. } => true,
        }
    }

    /// Returns `true` if this is an uninhabited type
    pub fn is_uninhabited(&self) -> bool {
        self.uninhabited
    }

    /// Returns `true` if the given variant is uninhabited.
    pub fn is_variant_uninhabited(&self, variant: VariantIdx) -> bool {
        match self.variants {
            Variants::Empty => true,
            Variants::Single { index } => variant != index || self.uninhabited,
            Variants::Multiple { ref variants, .. } => {
                variants.get(variant).map(|v| v.uninhabited).unwrap_or(true)
            }
        }
    }

    /// Returns `true` if this is a 1-ZST that is not `repr(C)`,
    /// or an array of such, or a `repr(transparent)` wrapper around such.
    pub fn has_trivial_abi(&self) -> bool {
        self.trivial_abi
    }
}

impl<FieldIdx: Idx, VariantIdx: Idx> fmt::Debug for LayoutData<FieldIdx, VariantIdx>
where
    FieldsShape<FieldIdx>: fmt::Debug,
    Variants<FieldIdx, VariantIdx>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // This is how `Layout` used to print before it become
        // `Interned<LayoutData>`. We print it like this to avoid having to update
        // expected output in a lot of tests.
        let LayoutData {
            size,
            align,
            backend_repr,
            fields,
            largest_niche,
            uninhabited,
            variants,
            max_repr_align,
            unadjusted_abi_align,
            trivial_abi,
            randomization_seed,
        } = self;
        f.debug_struct("Layout")
            .field("size", size)
            .field("align", align)
            .field("backend_repr", backend_repr)
            .field("fields", fields)
            .field("largest_niche", largest_niche)
            .field("uninhabited", uninhabited)
            .field("variants", variants)
            .field("max_repr_align", max_repr_align)
            .field("unadjusted_abi_align", unadjusted_abi_align)
            .field("trivial_abi", trivial_abi)
            .field("randomization_seed", randomization_seed)
            .finish()
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PointerKind {
    /// Shared reference. `frozen` indicates the absence of any `UnsafeCell`.
    SharedRef { frozen: bool },
    /// Mutable reference. `unpin` indicates the absence of any pinned data.
    MutableRef { unpin: bool },
    /// Box. `unpin` indicates the absence of any pinned data. `global` indicates whether this box
    /// uses the global allocator or a custom one.
    Box { unpin: bool, global: bool },
}

/// Encodes extra information we have about a pointer.
///
/// Note that this information is advisory only, and backends are free to ignore it:
/// if the information is wrong, that can cause UB, but if the information is absent,
/// that must always be okay.
#[derive(Copy, Clone, Debug)]
pub struct PointeeInfo {
    /// If this is `None`, then this is a raw pointer.
    pub safe: Option<PointerKind>,
    /// If `size` is not zero, then the pointer is either null or dereferenceable for this many bytes
    /// (independent of `safe`).
    ///
    /// "Dereferenceable" means that it's sound to add a speculative (spurious) read of the pointer.
    /// The backend is free to add such reads at will. (This is useful to hoist pointer reads out of
    /// loops without proving that the loop executes at least once, for example.)
    ///
    /// This can be used in both argument and return position, in both cases it means
    /// "dereferenceable right now" (function entry/return) (but could be freed any time later).
    pub size: Size,
    /// The pointer is guaranteed to be aligned this much (independent of `safe`).
    pub align: Align,
}

impl<FieldIdx: Idx, VariantIdx: Idx> LayoutData<FieldIdx, VariantIdx> {
    /// Returns `true` if the layout corresponds to an unsized type.
    #[inline]
    pub fn is_unsized(&self) -> bool {
        self.backend_repr.is_unsized()
    }

    #[inline]
    pub fn is_sized(&self) -> bool {
        self.backend_repr.is_sized()
    }

    /// Returns `true` if the type is sized and a 1-ZST (meaning it has size 0 and alignment 1).
    /// Do *not* use this if you are making ABI decisions; check `trivial_abi` instead.
    pub fn is_1zst(&self) -> bool {
        self.is_sized() && self.size.bytes() == 0 && self.align.bytes() == 1
    }

    /// Returns `true` if the size of the type is only known at runtime.
    pub fn is_scalable_vector(&self) -> bool {
        matches!(self.backend_repr, BackendRepr::SimdScalableVector { .. })
    }

    /// Returns the elements count of a scalable vector.
    pub fn scalable_vector_element_count(&self) -> Option<BackendLaneCount> {
        match self.backend_repr {
            BackendRepr::SimdScalableVector { count, .. } => Some(count),
            _ => None,
        }
    }

    /// Returns `true` if the type is a ZST and not unsized.
    ///
    /// Note that this does *not* imply that the type is irrelevant for layout! It can still have
    /// non-trivial alignment constraints. You probably want to use `is_1zst` or `trivial_abi`
    /// instead depending on whether you are dealing with layout or ABI.
    pub fn is_zst(&self) -> bool {
        match self.backend_repr {
            BackendRepr::Scalar(_)
            | BackendRepr::ScalarPair { .. }
            | BackendRepr::SimdScalableVector { .. }
            | BackendRepr::SimdVector { .. } => false,
            BackendRepr::Memory { sized } => sized && self.size.bytes() == 0,
        }
    }

    /// In the backend, a value with this type and layout is fully represented by
    /// its SSA value(s), independent of the contents of memory.
    ///
    /// For example, you can swap by reading both then writing both without using
    /// an alloca because the store of one cannot affect the value of the other.
    ///
    /// Any projection into a standalone type must also yield a standalone type,
    /// since it might not be in memory at all.
    #[inline]
    pub fn is_ssa_standalone(&self) -> bool {
        match self.backend_repr {
            BackendRepr::Memory { .. } => self.is_zst(),
            BackendRepr::Scalar(..)
            | BackendRepr::ScalarPair { .. }
            | BackendRepr::SimdVector { .. }
            | BackendRepr::SimdScalableVector { .. } => true,
        }
    }

    /// Checks if these two `Layout` are equal enough to be considered "the same for all function
    /// call ABIs". Note however that real ABIs depend on more details that are not reflected in the
    /// `Layout`; the `PassMode` need to be compared as well. Also note that we assume
    /// aggregates are passed via `PassMode::Indirect`, `PassMode::IndirectUnsized` or
    /// `PassMode::Cast`; more strict checks would otherwise be required.
    pub fn eq_abi(&self, other: &Self) -> bool {
        let LayoutData {
            size,
            align,
            backend_repr,
            // `trivial_abi` is not directly checked by codegen, but something went very wrong if it
            // does not match, so we check it anyway.
            trivial_abi,
            // We assume aggregates are passed via `Cast` or `Indirect*` so their details either
            // do not matter or they are checked by `PassMode::eq_abi`.
            fields: _,
            variants: _,
            // Inhabitedness and niches are not ABI-relevant.
            largest_niche: _,
            uninhabited: _,
            // max_repr_align and unadjusted_abi_align are not read directly by codegen
            // backends. They are only used to compute `PassMode`. So we can ignore them here, any
            // differences they may cause are picked up by the `PassMode` check.
            max_repr_align: _,
            unadjusted_abi_align: _,
            // The seed does not affect the ABI.
            randomization_seed: _,
        } = self;
        // The one thing that we are not capturing here is that for unsized types, the metadata must
        // also have the same ABI, and moreover that the same metadata leads to the same size. The
        // 2nd point is quite hard to check though.
        *size == other.size
            && *align == other.align
            && backend_repr.eq_up_to_validity(&other.backend_repr)
            && *trivial_abi == other.trivial_abi
    }
}

#[derive(Copy, Clone, Debug)]
pub enum StructKind {
    /// A tuple, closure, or univariant which cannot be coerced to unsized.
    AlwaysSized,
    /// A univariant, the last field of which may be coerced to unsized.
    MaybeUnsized,
    /// A univariant, but with a prefix of an arbitrary size & alignment (e.g., enum tag).
    Prefixed(Size, Align),
}

#[derive(Clone, Debug)]
pub enum AbiFromStrErr {
    /// not a known ABI
    Unknown,
    /// no "-unwind" variant can be used here
    NoExplicitUnwind,
}

/// The layout information for a variant.
///
/// For items with multiple variants ([`Variants::Multiple`]), the layout information of each
/// variant largely matches that of the overall item. So, instead of giving each one a new [`LayoutData`],
/// we use this struct, which stores only the information that differs between the variants.
///
/// See <https://github.com/rust-lang/rust/issues/113988> for more context.
// NOTE: This struct is generic over the FieldIdx for rust-analyzer usage.
#[derive(PartialEq, Eq, Hash, Clone, Debug)]
#[cfg_attr(feature = "nightly", derive(StableHash))]
pub struct VariantLayout<FieldIdx: Idx> {
    pub field_offsets: IndexVec<FieldIdx, Size>,
    fields_in_memory_order: IndexVec<u32, FieldIdx>,
    largest_niche: Option<Niche>,
    uninhabited: bool,
}

impl<FieldIdx: Idx> VariantLayout<FieldIdx> {
    pub fn from_layout(layout: LayoutData<FieldIdx, impl Idx>) -> Self {
        let FieldsShape::Arbitrary { offsets, in_memory_order } = layout.fields else {
            panic!("Layout of fields should be Arbitrary for variants");
        };

        Self {
            field_offsets: offsets,
            fields_in_memory_order: in_memory_order,
            largest_niche: layout.largest_niche,
            uninhabited: layout.uninhabited,
        }
    }

    pub fn is_uninhabited(&self) -> bool {
        self.uninhabited
    }

    pub fn has_fields(&self) -> bool {
        self.field_offsets.len() > 0
    }

    #[cfg(feature = "nightly")]
    fn last_field_in_memory_order(&self) -> Option<FieldIdx> {
        self.fields_in_memory_order.get(self.fields_in_memory_order.last_index()?).copied()
    }
}
