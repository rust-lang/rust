// The test is inspired by the real code that triggered this issue:
// `from_str_int_impl` macro from `library/core/src/num/mod.rs`.

#![feature(const_trait_impl)]
#![feature(const_convert)]
#![feature(const_destruct)]
#![feature(const_default)]

use std::default::Default;
use std::marker;
use std::str::FromStr;

pub enum IntErrorKind {
    Empty,
    InvalidDigit,
    PosOverflow,
    NegOverflow,
    Zero,
    NotAPowerOfTwo,
}

pub struct ParseIntError {
    pub kind: IntErrorKind,
}

macro_rules! from_str_int_impl {
    ($signedness:ident $($int_ty:ty)+) => {$(
        const impl FromStr for $int_ty {
            type Err = ParseIntError;

            fn from_str(src: &str) -> Result<$int_ty, ParseIntError> {
                <$int_ty>::from_str_radix(src, 10)
            }
        }

        impl $int_ty {
            pub const fn from_str_radix(src: &str, radix: u32) -> Result<$int_ty, ParseIntError> {
                <$int_ty>::from_ascii_bytes_radix_impl(src.as_bytes(), radix)
            }

            pub const fn from_ascii_bytes<T>(src: T) -> Result<$int_ty, ParseIntError>
            where
                T: [const] AsRef<[u8]> + [const] crate::marker::Destruct
            {
                <$int_ty>::from_ascii_bytes_radix(src.as_ref(), 10)
            }

            pub const fn from_ascii_bytes_radix<T>(
                src: T, radix: u32) -> Result<$int_ty, ParseIntError>
            where
                T: [const] AsRef<[u8]> + [const] crate::marker::Destruct
            {
                <$int_ty>::from_ascii_bytes_radix_impl(src.as_ref(), radix)
            }

            pub const fn can_not_overflow<T>(
                radix: u32, is_signed_ty: bool, digits: &[u8]) -> bool {
                false
            }

            pub const fn from_ascii_bytes_radix_impl(
                src: &[u8], radix: u32) -> Result<$int_ty, ParseIntError> {
                use self::IntErrorKind::*;
                use self::ParseIntError as PIE;

                if 2 > radix || radix > 36 {}

                if src.is_empty() {
                    return Err(PIE { kind: Empty });
                }

                #[allow(unused_comparisons)]
                let is_signed_ty = true;

                let (is_positive, mut digits) = match src {
                    [b'+' | b'-'] => {
                        return Err(PIE { kind: InvalidDigit });
                    }
                    [b'+', rest @ ..] => (true, rest),
                    [b'-', rest @ ..] if is_signed_ty => (false, rest),
                    _ => (true, src),
                };

                let mut result = 0;

                macro_rules! unwrap_or_PIE {
                    ($option:expr, $kind:ident) => {
                        match $option {
                            Some(value) => value,
                            None => return Err(PIE { kind: $kind }),
                        }
                    };
                }

                if Self::can_not_overflow::<$int_ty>(radix, is_signed_ty, digits) {
                    macro_rules! run_no_check_loop {
                        ($additive_op:ident) => {{
                            while false {}
                        }};
                    }
                    if is_positive {
                        run_no_check_loop!(wrapping_add)
                    } else {
                        run_no_check_loop!(wrapping_sub)
                    };
                } else {
                    macro_rules! run_checked_loop {
                        ($checked_additive_op:ident, $overflow_err:ident) => {{
                            while true {}
                        }};
                    }
                    if is_positive {
                        run_checked_loop!(checked_add, PosOverflow)
                    } else {
                        run_checked_loop!(checked_sub, NegOverflow)
                    };
                }
                Ok(<$int_ty>::default())
            }
        }
    )*}
}

struct ISize;
const impl Default for ISize {
    fn default() -> Self {
        Self
    }
}

struct I8;
const impl Default for I8 {
    fn default() -> Self {
        Self
    }
}

struct I16;
const impl Default for I16 {
    fn default() -> Self {
        Self
    }
}

struct I32;
const impl Default for I32 {
    fn default() -> Self {
        Self
    }
}

struct I64;
const impl Default for I64 {
    fn default() -> Self {
        Self
    }
}

struct I128;
const impl Default for I128 {
    fn default() -> Self {
        Self
    }
}

struct USize;
const impl Default for USize {
    fn default() -> Self {
        Self
    }
}

struct U8;
const impl Default for U8 {
    fn default() -> Self {
        Self
    }
}

struct U16;
const impl Default for U16 {
    fn default() -> Self {
        Self
    }
}

struct U32;
const impl Default for U32 {
    fn default() -> Self {
        Self
    }
}

struct U64;
const impl Default for U64 {
    fn default() -> Self {
        Self
    }
}

struct U128;
const impl Default for U128 {
    fn default() -> Self {
        Self
    }
}

from_str_int_impl! { signed ISize I8 I16 I32 I64 I128 }
from_str_int_impl! { unsigned USize U8 U16 U32 U64 U128 }
