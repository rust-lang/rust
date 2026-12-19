//! Operations related to UTF-8 validation.

use super::dfa::Utf8Dfa;
use super::{Utf8Error, from_utf8_unchecked};
use crate::hint::{cold_path, select_unpredictable};
use crate::intrinsics::const_eval_select;
use crate::num::niche_types::NonAsciiCodePoint;

/// Returns the initial codepoint accumulator for the first byte.
/// The first byte is special, only want bottom 5 bits for width 2, 4 bits
/// for width 3, and 3 bits for width 4.
#[inline]
const fn utf8_first_byte(byte: u8, width: u32) -> u32 {
    (byte & (0x7F >> width)) as u32
}

/// Returns the value of `ch` updated with continuation byte `byte`.
#[inline]
const fn utf8_acc_cont_byte(ch: u32, byte: u8) -> u32 {
    (ch << 6) | (byte & CONT_MASK) as u32
}

/// Checks whether the byte is a UTF-8 continuation byte (i.e., starts with the
/// bits `10`).
#[inline]
pub(super) const fn utf8_is_cont_byte(byte: u8) -> bool {
    (byte as i8) < -64
}

/// Reads the next code point out of a byte iterator (assuming a
/// UTF-8-like encoding).
///
/// # Safety
///
/// `bytes` must produce a valid UTF-8-like (UTF-8 or WTF-8) string
#[unstable(feature = "str_internals", issue = "none")]
#[inline]
pub unsafe fn next_code_point<'a, I: Iterator<Item = &'a u8>>(bytes: &mut I) -> Option<u32> {
    // Decode UTF-8
    let x = *bytes.next()?;
    if x < 128 {
        return Some(x as u32);
    }

    crate::hint::cold_path();

    // Multibyte case follows
    // Decode from a byte combination out of: [[[x y] z] w]
    // NOTE: Performance is sensitive to the exact formulation here
    let init = utf8_first_byte(x, 2);
    // SAFETY: `bytes` produces an UTF-8-like string,
    // so the iterator must produce a value here.
    let y = unsafe { *bytes.next().unwrap_unchecked() };
    let mut ch = utf8_acc_cont_byte(init, y);
    if x >= 0xE0 {
        // [[x y z] w] case
        // 5th bit in 0xE0 .. 0xEF is always clear, so `init` is still valid
        // SAFETY: `bytes` produces an UTF-8-like string,
        // so the iterator must produce a value here.
        let z = unsafe { *bytes.next().unwrap_unchecked() };
        let y_z = utf8_acc_cont_byte((y & CONT_MASK) as u32, z);
        ch = init << 12 | y_z;
        if x >= 0xF0 {
            // [x y z w] case
            // use only the lower 3 bits of `init`
            // SAFETY: `bytes` produces an UTF-8-like string,
            // so the iterator must produce a value here.
            let w = unsafe { *bytes.next().unwrap_unchecked() };
            ch = (init & 7) << 18 | utf8_acc_cont_byte(y_z, w);
        }
    }

    // SAFETY: A multibyte sequence in UTF-8 or WTF-8 encodes at least U+0080.
    Some(unsafe { NonAsciiCodePoint::new_unchecked(ch) }.as_inner())
}

/// Reads the last code point out of a byte iterator (assuming a
/// UTF-8-like encoding).
///
/// # Safety
///
/// `bytes` must produce a valid UTF-8-like (UTF-8 or WTF-8) string
#[inline]
pub(super) unsafe fn next_code_point_reverse<'a, I>(bytes: &mut I) -> Option<u32>
where
    I: DoubleEndedIterator<Item = &'a u8>,
{
    // Decode UTF-8
    let w = match *bytes.next_back()? {
        next_byte if next_byte < 128 => return Some(next_byte as u32),
        back_byte => back_byte,
    };

    crate::hint::cold_path();

    // Multibyte case follows
    // Decode from a byte combination out of: [x [y [z w]]]
    let mut ch;
    // SAFETY: `bytes` produces an UTF-8-like string,
    // so the iterator must produce a value here.
    let z = unsafe { *bytes.next_back().unwrap_unchecked() };
    ch = utf8_first_byte(z, 2);
    if utf8_is_cont_byte(z) {
        // SAFETY: `bytes` produces an UTF-8-like string,
        // so the iterator must produce a value here.
        let y = unsafe { *bytes.next_back().unwrap_unchecked() };
        ch = utf8_first_byte(y, 3);
        if utf8_is_cont_byte(y) {
            // SAFETY: `bytes` produces an UTF-8-like string,
            // so the iterator must produce a value here.
            let x = unsafe { *bytes.next_back().unwrap_unchecked() };
            ch = utf8_first_byte(x, 4);
            ch = utf8_acc_cont_byte(ch, y);
        }
        ch = utf8_acc_cont_byte(ch, z);
    }
    ch = utf8_acc_cont_byte(ch, w);

    // SAFETY: A multibyte sequence in UTF-8 or WTF-8 encodes at least U+0080.
    Some(unsafe { NonAsciiCodePoint::new_unchecked(ch) }.as_inner())
}

/// Returns true iff all bytes of `block` are ASCII.
#[inline(always)]
fn is_ascii_block<const N: usize>(block: &[u8; N]) -> bool {
    cfg_select! {
        any(
            all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"),
            all(target_arch = "loongarch64", target_feature = "lsx"),
            all(target_arch = "aarch64", target_feature = "neon"),
        ) => {
            use crate::simd::Simd;
            use crate::simd::cmp::SimdPartialOrd;

            const { assert!(N % 16 == 0) };
            let mut or = Simd::<u8, 16>::splat(0);
            for chunk in block.as_chunks::<16>().0 {
                or |= Simd::from_array(*chunk);
            }
            or.simd_lt(Simd::splat(0x80)).all()
        }
        _ => {
            const { assert!(N % size_of::<usize>() == 0) };
            let mut or = 0;
            for chunk in block.as_chunks::<{ size_of::<usize>() }>().0 {
                or |= usize::from_ne_bytes(*chunk);
            }
            or & (usize::MAX / 255 * 0x80) == 0
        }
    }
}

/// Returns `bytes` as a `&str` if it is valid UTF-8. Returning the `&str`
/// rather than `()` lets the calls to `validate_utf8_long` and
/// `validate_utf8_tail` be tail calls.
#[inline(always)]
#[rustc_allow_const_fn_unstable(const_eval_select)] // fallback impl has same behavior
pub(super) const fn run_utf8_validation(bytes: &[u8]) -> Result<&str, Utf8Error> {
    const_eval_select!(
        @capture { bytes: &[u8] } -> Result<&str, Utf8Error>:
        if const {
            // SAFETY: `start` is 0 and `dfa` is the start state.
            unsafe { validate_utf8_tail(bytes, 0, Utf8Dfa::new()) }
        } else {
            validate_utf8(bytes)
        }
    )
}

/// The runtime implementation of [`run_utf8_validation`].
#[inline(always)]
fn validate_utf8(bytes: &[u8]) -> Result<&str, Utf8Error> {
    let len = bytes.len();
    if len == 0 {
        // SAFETY: an empty slice is valid UTF-8.
        return Ok(unsafe { from_utf8_unchecked(bytes) });
    }

    // Accept short ASCII inputs with minimal branching on their exact length.
    let is_short_ascii = if len < 16 {
        /// We read from this instead of going out-of-bounds. Aligned so it sits
        /// within one cache line.
        #[repr(align(8))]
        struct Zeros([u8; 8]);
        static ZEROS: Zeros = Zeros([0; 8]);

        // Split len up in 8 + 4 + 2 + 1 byte components. We read a component if
        // its corresponding bit in the length is set, offset by the previously
        // read components. It's fastest to just always read the last byte since
        // we already checked len != 0.
        let s8 = select_unpredictable(len & 8 != 0, bytes, &ZEROS.0);
        let s4 = select_unpredictable(len & 4 != 0, &bytes[len & 8..], &ZEROS.0);
        let s2 = select_unpredictable(len & 2 != 0, &bytes[len & 12..], &ZEROS.0);
        let p8 = u64::from_ne_bytes(*s8.first_chunk().unwrap());
        let p4 = u32::from_ne_bytes(*s4.first_chunk().unwrap());
        let p2 = u16::from_ne_bytes(*s2.first_chunk().unwrap());
        (p8 | p4 as u64 | p2 as u64 | bytes[len - 1] as u64) & 0x8080808080808080 == 0
    } else if len <= 32 {
        is_ascii_block(bytes.first_chunk::<16>().unwrap())
            & is_ascii_block(bytes.last_chunk::<16>().unwrap())
    } else {
        return validate_utf8_long(bytes);
    };

    if is_short_ascii {
        // SAFETY: `bytes` is ASCII.
        Ok(unsafe { from_utf8_unchecked(bytes) })
    } else {
        // SAFETY: `start` is 0 and `dfa` is the start state.
        unsafe { validate_utf8_tail(bytes, 0, Utf8Dfa::new()) }
    }
}

/// Validates `bytes`, which is longer than 32 bytes, in 32-byte blocks, then
/// passes the rest to `validate_utf8_tail`.
#[inline(never)]
fn validate_utf8_long(bytes: &[u8]) -> Result<&str, Utf8Error> {
    let len = bytes.len();

    // The bytes before `unvalidated` are valid and `dfa` is the state after
    // them (or the sync state, right after stepping back).
    let mut unvalidated = bytes;
    let mut dfa = Utf8Dfa::new();
    loop {
        let rest = unvalidated.len();
        if rest < 32 {
            if rest == 0 {
                break;
            }

            // Enlarge our tail so that we can handle most if not all of our
            // tail in the 32-byte bulk loop rather than in validate_utf8_tail.
            // Since we're backtracking we have to make sure our DFA re-syncs
            // properly, so we always backtrack at least 4 bytes into what
            // we've already validated.
            let from_end = (4 + rest).max(32);
            unvalidated = &bytes[len - from_end..];
            dfa = Utf8Dfa::new_sync();
        }
        let block = unvalidated.first_chunk::<32>().unwrap();

        if is_ascii_block(block) {
            // Simulate the entire ASCII block by just stepping once.
            let mut next = dfa;
            next.step(0);
            if !next.is_accepting() {
                break;
            }
            dfa = next;
            unvalidated = &unvalidated[32..];

            // Skip further ASCII blocks. The first step aligns to 32 bytes
            // so the loads after it don't cross cache lines.
            let mut step = 32 - unvalidated.as_ptr().addr() % 32;
            while let Some(block) = unvalidated.first_chunk::<32>()
                && is_ascii_block(block)
            {
                unvalidated = &unvalidated[step..];
                step = 32;
            }
            continue;
        }

        // Use instruction-level parallelism to process 32 bytes. Bytes 14..18
        // are validated by dfa1, and used to sync dfa2. If they are invalid
        // dfa2 might be nonsense, but the error check on dfa1 catches that.
        let mut dfa1 = dfa;
        let mut dfa2 = Utf8Dfa::new_sync();
        let mut i = 0;
        while i < 18 {
            dfa1.step(block[i]);
            dfa2.step(block[14 + i]);
            i += 1;
        }
        if dfa1.is_error() | dfa2.is_error() {
            // The byte loop finds the error.
            break;
        }
        dfa = dfa2;
        unvalidated = &unvalidated[32..];
    }

    // SAFETY: we've maintained dfa appropriately to process unvalidated.
    unsafe { validate_utf8_tail(bytes, len - unvalidated.len(), dfa) }
}

/// Validates `bytes[start..]` byte by byte, finding the exact position of an
/// error.
///
/// # Safety
///
/// Stepping `dfa` through `bytes[start..]` must give the same result as
/// stepping `Utf8Dfa::new()` through all of `bytes`.
#[inline(never)]
const unsafe fn validate_utf8_tail(
    bytes: &[u8],
    start: usize,
    mut dfa: Utf8Dfa,
) -> Result<&str, Utf8Error> {
    let len = bytes.len();
    let unvalidated = dfa.step_until_error(bytes.split_at(start).1);

    if unvalidated.is_empty() && dfa.is_accepting() {
        // SAFETY: the DFA accepted `bytes[start..]`, so by the contract it
        // accepts all of `bytes`.
        Ok(unsafe { from_utf8_unchecked(bytes) })
    } else {
        cold_path();
        let incomplete_len = dfa.incomplete_codepoint_prefix_len();
        let error_len = if unvalidated.is_empty() {
            None
        } else if incomplete_len == 0 {
            Some(1)
        } else {
            Some(incomplete_len as u8)
        };
        Err(Utf8Error { valid_up_to: len - unvalidated.len() - incomplete_len, error_len })
    }
}

// https://tools.ietf.org/html/rfc3629
const UTF8_CHAR_WIDTH: &[u8; 256] = &[
    // 1  2  3  4  5  6  7  8  9  A  B  C  D  E  F
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 1
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 2
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 3
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 4
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 5
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 6
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 7
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 8
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 9
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // A
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // B
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // C
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // D
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, // E
    4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // F
];

/// Given a first byte, determines how many bytes are in this UTF-8 character.
#[unstable(feature = "str_internals", issue = "none")]
#[must_use]
#[inline]
pub const fn utf8_char_width(b: u8) -> usize {
    UTF8_CHAR_WIDTH[b as usize] as usize
}

/// Mask of the value bits of a continuation byte.
const CONT_MASK: u8 = 0b0011_1111;
