//! Regression test for <https://github.com/rust-lang/rust/pull/167041#issuecomment-7408089775>:
//! fake borrows created on dereferenced pointers above other fake-borrowed places are always
//! shallow.
//@ compile-flags: --crate-type=lib
//@ check-pass

const C: [u8; 4] = [1, 2, 3, 4];
const D: [u8; 4] = [0, 2, 3, 4];

pub fn assign_sibling_field(r: &mut ([u8; 4], u8)) -> u32 {
    // `C` and `D` are compared against in aggregate, so `r.0` is deeply fake-borrowed.
    match r.0 {
        C if {
            // The fake borrow on `r` is shallow, so we can assign to `r.1`.
            r.1 = 0;
            false
        } => 1,
        D => 2,
        _ => 3,
    }
}

pub fn assign_sibling_field_slice(r: &mut (&[u8], u8)) -> u32 {
    match r.0 {
        &[1, 2, 3, 4] => 0,
        // As above, this byte string is compared against in aggregate.
        b"\x01\x02\x03\x05" if {
            r.1 = 0;
            false
        } => 1,
        _ => 3,
    }
}
