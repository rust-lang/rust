//! Regression test for <https://github.com/rust-lang/rust/issues/168256>.
//!
//! Constant array patterns are compared with the scrutinee as a whole.
//! Check that this does not take a reference to the scrutinee, which would be
//! rejected for an under-aligned field of a packed struct, and that the
//! comparison gives the right result for such a field.
//!
//! Also check the cases that were never rejected: sufficiently aligned fields,
//! and patterns that are still compared element by element.
//@ run-pass

const U8S: [u8; 4] = [1, 2, 3, 4];
const U16S: [u16; 4] = [1, 2, 3, 0x1234];
const SHORT: [u16; 3] = [1, 2, 0x1234];
const U32S: [u32; 4] = [1, 2, 3, 0x12345678];
const NESTED: [[u16; 4]; 2] = [[1, 2, 3, 4], [5, 6, 7, 8]];

// The leading `u8` puts the other fields at odd offsets.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, packed)]
struct Packed {
    tag: u8,
    u8s: [u8; 4],
    u16s: [u16; 4],
    short: [u16; 3],
    nested: [[u16; 4]; 2],
}

const PACKED: Packed = Packed { tag: 1, u8s: U8S, u16s: U16S, short: SHORT, nested: NESTED };

#[repr(C, packed(2))]
struct Packed2 {
    tag: u8,
    u16s: [u16; 4],
    u32s: [u32; 4],
}

const PACKED2: Packed2 = Packed2 { tag: 1, u16s: U16S, u32s: U32S };

fn field(x: &Packed) -> bool {
    matches!(x.u16s, U16S)
}

fn field_with_guard(x: &Packed, guard: bool) -> bool {
    match x.u16s {
        U16S if guard => true,
        _ => false,
    }
}

fn field_in_closure(x: Packed) -> bool {
    let check = || matches!(x.u16s, U16S);
    check()
}

fn nested_field(x: &Packed) -> bool {
    matches!(x.nested, NESTED)
}

fn destructured(x: &Packed) -> bool {
    matches!(x, Packed { tag: 1, u16s: U16S, .. })
}

fn whole_struct(x: Packed) -> bool {
    matches!(x, PACKED)
}

fn packed2_field(x: &Packed2) -> bool {
    matches!(x.u32s, U32S)
}

// `u8` is never under-aligned.
fn u8_field(x: &Packed) -> bool {
    matches!(x.u8s, U8S)
}

// `packed(2)` does not lower the alignment of `u16`.
fn packed2_aligned_field(x: &Packed2) -> bool {
    matches!(x.u16s, U16S)
}

fn inline(x: &Packed) -> bool {
    matches!(x.u16s, [1, 2, 3, 0x1234])
}

fn short_field(x: &Packed) -> bool {
    matches!(x.short, SHORT)
}

const fn field_in_const_fn(x: &Packed) -> bool {
    matches!(x.u16s, U16S)
}

fn main() {
    let different_tag = Packed { tag: 2, ..PACKED };
    // These differ from the constants only in the last element, which would be
    // missed if the length were given in elements rather than in bytes.
    let different_u16s = Packed { u16s: [1, 2, 3, 0x1235], ..PACKED };
    let different_nested = Packed { nested: [[1, 2, 3, 4], [5, 6, 7, 9]], ..PACKED };

    assert!(field(&PACKED));
    assert!(!field(&different_u16s));

    assert!(field_with_guard(&PACKED, true));
    assert!(!field_with_guard(&PACKED, false));
    assert!(!field_with_guard(&different_u16s, true));

    assert!(field_in_closure(PACKED));
    assert!(!field_in_closure(different_u16s));

    assert!(nested_field(&PACKED));
    assert!(!nested_field(&different_nested));

    assert!(destructured(&PACKED));
    assert!(!destructured(&different_tag));
    assert!(!destructured(&different_u16s));

    assert!(whole_struct(PACKED));
    assert!(!whole_struct(different_tag));
    assert!(!whole_struct(different_u16s));
    assert!(!whole_struct(different_nested));

    assert!(packed2_field(&PACKED2));
    assert!(!packed2_field(&Packed2 { u32s: [1, 2, 3, 0x12345679], ..PACKED2 }));

    assert!(u8_field(&PACKED));
    assert!(!u8_field(&Packed { u8s: [1, 2, 3, 5], ..PACKED }));

    assert!(packed2_aligned_field(&PACKED2));
    assert!(!packed2_aligned_field(&Packed2 { u16s: [1, 2, 3, 0x1235], ..PACKED2 }));

    assert!(inline(&PACKED));
    assert!(!inline(&different_u16s));

    assert!(short_field(&PACKED));
    assert!(!short_field(&Packed { short: [1, 2, 0x1235], ..PACKED }));

    assert!(field_in_const_fn(&PACKED));
    assert!(!field_in_const_fn(&different_u16s));
    const { assert!(field_in_const_fn(&PACKED)) };
}
