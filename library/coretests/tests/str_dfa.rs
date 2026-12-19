#![feature(str_internals)]
#![expect(internal_features)]

use core::ops::RangeInclusive;
use core::str::Utf8Dfa;

// A formal specification of our 13-state UTF-8 verification DFA. This DFA
// is not minimal, but it has the nice property of being able to tell
// exactly how many bytes we've consumed so far to form our current
// codepoint. This allows us to very quickly backtrack on an error by
// inspecting our previous state. It also has a sync state, which stays in the
// sync state on continuation bytes and otherwise behaves like the accept state.
const NUM_STATES: usize = 13;
const S_ERROR: u8 = 0;
const S_ACC: u8 = 1;
const S_SYNC: u8 = 2;
const S_1_OF_2: u8 = 3;
const S_1_OF_3: u8 = 4;
const S_2_OF_3: u8 = 5;
const S_1_OF_4: u8 = 6;
const S_2_OF_4: u8 = 7;
const S_3_OF_4: u8 = 8;
const S_E0: u8 = 9;
const S_ED: u8 = 10;
const S_F0: u8 = 11;
const S_F4: u8 = 12;

// For each range of input bytes we have a mapping of (State -> State)
// transitions which would occur if we saw that input byte.
#[rustfmt::skip]
const TRANSITIONS: &'static [(RangeInclusive<u8>, [u8; NUM_STATES])] = &[
    // Input       S_ERROR,  S_ACC     S_SYNC    S_1_OF_2  S_1_OF_3  S_2_OF_3  S_1_OF_4  S_2_OF_4  S_3_OF_4  S_E0      S_ED      S_F0      S_F4
    (0x00..=0x7f, [S_ERROR,  S_ACC,    S_ACC,    S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0x80..=0x8f, [S_ERROR,  S_ERROR,  S_SYNC,   S_ACC,    S_2_OF_3, S_ACC,    S_2_OF_4, S_3_OF_4, S_ACC,    S_ERROR,  S_2_OF_3, S_ERROR,  S_2_OF_4]),
    (0x90..=0x9f, [S_ERROR,  S_ERROR,  S_SYNC,   S_ACC,    S_2_OF_3, S_ACC,    S_2_OF_4, S_3_OF_4, S_ACC,    S_ERROR,  S_2_OF_3, S_2_OF_4, S_ERROR ]),
    (0xa0..=0xbf, [S_ERROR,  S_ERROR,  S_SYNC,   S_ACC,    S_2_OF_3, S_ACC,    S_2_OF_4, S_3_OF_4, S_ACC,    S_2_OF_3, S_ERROR,  S_2_OF_4, S_ERROR ]),
    (0xc0..=0xc1, [S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xc2..=0xdf, [S_ERROR,  S_1_OF_2, S_1_OF_2, S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xe0..=0xe0, [S_ERROR,  S_E0,     S_E0,     S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xe1..=0xec, [S_ERROR,  S_1_OF_3, S_1_OF_3, S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xed..=0xed, [S_ERROR,  S_ED,     S_ED,     S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xee..=0xef, [S_ERROR,  S_1_OF_3, S_1_OF_3, S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xf0..=0xf0, [S_ERROR,  S_F0,     S_F0,     S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xf1..=0xf3, [S_ERROR,  S_1_OF_4, S_1_OF_4, S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xf4..=0xf4, [S_ERROR,  S_F4,     S_F4,     S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
    (0xf5..=0xff, [S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR,  S_ERROR ]),
];

// For each state (except the error and sync states) we can find the
// length of the valid prefix we've consumed.
const PREFIX_LEN: [usize; NUM_STATES] = [0, 0, 0, 1, 1, 2, 1, 2, 3, 1, 1, 1, 1];

// State mapping found by a SAT solver satisfying the constraints here.
// S_ERROR stands for every shift amount not used by one of the other
// states, 1 is one of them.
const STATE_MAPPING: [u32; NUM_STATES] = [1, 2, 16, 13, 7, 30, 9, 15, 0, 22, 19, 26, 20];

fn is_valid(shift_state: u32) -> bool {
    STATE_MAPPING[1..].contains(&shift_state)
}

/// The state after stepping from the raw state `from` on `byte`, as a shift
/// amount.
fn next_state(from: u32, byte: u8) -> u32 {
    let mut dfa = Utf8Dfa::from_raw(from);
    dfa.step(byte);
    dfa.raw() % 32
}

#[test]
fn shift_dfa_implements_dfa() {
    // Each state distinguishable.
    for i in 0..NUM_STATES {
        for j in 0..NUM_STATES {
            if i != j {
                assert!(STATE_MAPPING[i] != STATE_MAPPING[j]);
            }
        }
    }

    // Our distinguished states are as advertised.
    assert_eq!(Utf8Dfa::new().raw(), STATE_MAPPING[S_ACC as usize]);
    assert_eq!(Utf8Dfa::new_sync().raw(), STATE_MAPPING[S_SYNC as usize]);
    assert!(!is_valid(STATE_MAPPING[S_ERROR as usize]));

    // The transitions are as specified, for each byte.
    for byte in 0..=u8::MAX {
        let (_r, transitions) = TRANSITIONS.iter().find(|(r, _t)| r.contains(&byte)).unwrap();
        for (from_state, to_state) in transitions.iter().enumerate().skip(1) {
            let next = next_state(STATE_MAPPING[from_state], byte);
            if *to_state == S_ERROR {
                assert!(!is_valid(next));
            } else {
                assert_eq!(next, STATE_MAPPING[*to_state as usize]);
            }
        }

        // Error states stay error states.
        for shift_state in (0..32).filter(|s| !is_valid(*s)) {
            assert!(!is_valid(next_state(shift_state, byte)));
        }
    }

    // Junk for the upper bits of the state word, which must not matter:
    // only the low 5 bits are the state.
    const UPPER_BITS: [u32; 3] = [0, 0x12345 << 5, !0b11111];

    // Check the accessors, with junk in the upper bits of the state.
    for hi in UPPER_BITS {
        for shift_state in 0..32 {
            assert_eq!(Utf8Dfa::from_raw(shift_state | hi).is_error(), !is_valid(shift_state));
        }
        for state in 1..NUM_STATES {
            let dfa = Utf8Dfa::from_raw(STATE_MAPPING[state] | hi);
            assert_eq!(dfa.is_accepting(), state == S_ACC as usize);
            if state != S_SYNC as usize {
                assert_eq!(dfa.incomplete_codepoint_prefix_len(), PREFIX_LEN[state]);
            }
        }
    }
}
