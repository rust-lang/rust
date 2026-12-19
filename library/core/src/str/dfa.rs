//! A shift-DFA for validating UTF-8, one byte at a time. Public only so that
//! `coretests` can check its tables against a readable version of the DFA.

use crate::ops::RangeInclusive;

/// A UTF-8 validating DFA, whose state is a shift amount into its transition
/// table.
#[derive(Copy, Clone, Debug)]
#[unstable(feature = "str_internals", issue = "none")]
#[doc(hidden)]
pub struct Utf8Dfa(u32);

#[unstable(feature = "str_internals", issue = "none")]
impl Utf8Dfa {
    /// Returns a DFA in the given raw state, of which only the low 5 bits
    /// matter.
    #[inline(always)]
    pub const fn from_raw(state: u32) -> Self {
        Self(state)
    }

    /// Returns the raw state of the DFA.
    #[inline(always)]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns a new DFA representing the empty string.
    #[inline(always)]
    pub const fn new() -> Self {
        Self(ACCEPT_STATE)
    }

    /// Returns a new DFA in the sync state, for validating from an arbitrary
    /// position: it skips continuation bytes and then behaves like `new()`.
    #[inline(always)]
    pub const fn new_sync() -> Self {
        Self(SYNC_STATE)
    }

    /// Returns true iff all bytes seen so far form a valid UTF-8 string.
    #[inline(always)]
    pub const fn is_accepting(&self) -> bool {
        self.0 & 0b11111 == ACCEPT_STATE
    }

    /// Returns true iff an invalid UTF-8 byte has been encountered.
    ///
    /// Every shift amount not used by a valid or sync state is an error state,
    /// and this set of error states is closed under all transitions.
    #[inline(always)]
    pub const fn is_error(&self) -> bool {
        VALID_STATE_MASK.wrapping_shr(self.0) & 1 == 0
    }

    /// Iff all bytes seen so far form the start of a valid UTF-8 string this
    /// returns the length of the current unfinished codepoint in bytes.
    #[inline(always)]
    pub const fn incomplete_codepoint_prefix_len(&self) -> usize {
        // Reading the magic at state + PREFIX_LEN_ADD instead of at state moves
        // the neighbouring states 19 and 20 to bits 31 and 0, so their 2-bit
        // fields don't overlap in conflicting ways.
        (SHIFT_PREFIX_LEN.wrapping_shr(self.0.wrapping_add(PREFIX_LEN_ADD)) % 4) as usize
    }

    /// Feeds the bytes of `bytes` into the DFA up to the first one that would
    /// be an error, and returns the rest of `bytes`, starting at that byte.
    #[inline(always)]
    pub const fn step_until_error<'a>(&mut self, mut bytes: &'a [u8]) -> &'a [u8] {
        // `step` and `is_error` written out as plain arithmetic, as const eval
        // counts every function call much more towards its step limit.
        while let [byte, tail @ ..] = bytes {
            let next = SHIFT_DFA.0[*byte as usize] >> (self.0 & 31);
            if (VALID_STATE_MASK >> (next & 31)) & 1 == 0 {
                break;
            }
            self.0 = next;
            bytes = tail;
        }
        bytes
    }

    /// Feeds one byte of data into the DFA.
    #[inline(always)]
    pub const fn step(&mut self, byte: u8) {
        self.0 = SHIFT_DFA.0[byte as usize].wrapping_shr(self.0);
    }
}

// What follows is a bunch of 'magic' constants which were found by a SAT
// solver. See `coretests/tests/str_dfa.rs` for the readable variant of the DFA,
// which verifies that this Shift-DFA implements the original readable DFA.
const SHIFT_PREFIX_LEN: u32 = 0b10010010001010000011100001000101;
const PREFIX_LEN_ADD: u32 = 12;
const VALID_STATE_MASK: u32 = 0b01000100010110011010001010000101;
const ACCEPT_STATE: u32 = 2;
const SYNC_STATE: u32 = 16;

/// 1KiB transition table for the UTF-8 Shift-DFA, aligned to a cache line
/// boundary to reduce the cache footprint.
#[repr(align(128))]
struct ShiftDfa([u32; 256]);

static SHIFT_DFA: ShiftDfa = const {
    const SHIFT_TRANSITIONS: &'static [(RangeInclusive<u8>, u32)] = &[
        (0x00..=0x7f, 0b11001010111000101011101110001010),
        (0x80..=0x8f, 0b10101110111100000101111100100010),
        (0x90..=0x9f, 0b10111111111100000101111100100010),
        (0xa0..=0xbf, 0b10111111100100000101111100100010),
        (0xc0..=0xc1, 0b11000110001100011000110010111011),
        (0xc2..=0xdf, 0b11001011100011011100011000110111),
        (0xe0..=0xe0, 0b11000110010101100101110111011001),
        (0xe1..=0xec, 0b11001000110001110111011100011101),
        (0xed..=0xed, 0b11000110001100110001100011001100),
        (0xee..=0xef, 0b11001000110001110111011100011101),
        (0xf0..=0xf0, 0b11001011101110101110111011101011),
        (0xf1..=0xf3, 0b11001000110010010111011100100101),
        (0xf4..=0xf4, 0b11000110010101000110010101010001),
        (0xf5..=0xff, 0b11000110001100011000110010111011),
    ];

    let mut out = [0u32; 256];
    let mut byte = 0;
    let mut transition_idx = 0;
    while byte <= 255 {
        out[byte] = SHIFT_TRANSITIONS[transition_idx].1;
        byte += 1;
        if byte > *SHIFT_TRANSITIONS[transition_idx].0.end() as usize {
            transition_idx += 1;
        }
    }

    ShiftDfa(out)
};
