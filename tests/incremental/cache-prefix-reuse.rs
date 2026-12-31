// Verify that reusing the previous session's serialized `query-cache.bin` prefix
// across multiple incremental revisions preserves green query values, spans,
// hygiene (`SyntaxContext` / `ExpnId`), and const allocation (`AllocId`) identity,
// and passes full ICH verification afterwards.

//@ revisions: rpass1 rpass2 rpass3 rpass4
//@ [rpass1] compile-flags: -Z incremental-verify-ich=no
//@ [rpass2] compile-flags: -Z incremental-verify-ich=no
//@ [rpass3] compile-flags: -Z incremental-verify-ich=no
//@ [rpass4] compile-flags: -Z incremental-verify-ich

macro_rules! define_const_fn {
    ($name:ident, $bytes:expr, $val:expr) => {
        pub const BLOB: &[u8] = $bytes;

        pub fn $name() -> usize {
            let label = concat!("item_", stringify!($name));
            BLOB.len() + label.len() - BLOB.len() - label.len() + $val
        }
    };
}

mod unchanged_a {
    define_const_fn!(value, b"const_alloc_a", 10);
    pub const SHARED_A: &[u8] = b"shared_alloc_identity";
}

mod unchanged_b {
    define_const_fn!(value, b"const_alloc_b", 20);
    // Shares the exact same `GlobalAlloc::Memory` `AllocId` as `unchanged_a::SHARED_A`.
    pub const SHARED_B: &[u8] = super::unchanged_a::SHARED_A;
}

mod edited {
    #[cfg(rpass1)]
    define_const_fn!(value, b"rev1", 1);

    #[cfg(rpass2)]
    define_const_fn!(value, b"rev2", 2);

    #[cfg(rpass3)]
    define_const_fn!(value, b"rev3", 3);

    #[cfg(rpass4)]
    define_const_fn!(value, b"rev4", 3);

    // In rpass2, force `SHARED_A` to be loaded from disk and re-encoded in memory
    // while `SHARED_B` remains untouched green in the previous cache prefix.
    #[cfg(rpass2)]
    pub const RELOAD_A: u8 = super::unchanged_a::SHARED_A[0];

    // In rpass3/rpass4, verify `SHARED_A` and `SHARED_B` still decode to the exact
    // same `AllocId` (otherwise `offset_from` fails CTFE with E0080).
    #[cfg(any(rpass3, rpass4))]
    pub const SAME_ALLOC_OFFSET: isize = unsafe {
        super::unchanged_b::SHARED_B
            .as_ptr()
            .offset_from(super::unchanged_a::SHARED_A.as_ptr())
    };
}

fn main() {
    let expected = if cfg!(rpass1) {
        31
    } else if cfg!(rpass2) {
        32
    } else {
        33
    };
    assert_eq!(unchanged_a::value() + unchanged_b::value() + edited::value(), expected);
    #[cfg(rpass1)]
    assert_eq!(unchanged_a::SHARED_A[0] + unchanged_b::SHARED_B[0], b's' * 2);
    #[cfg(rpass2)]
    assert_eq!(edited::RELOAD_A, b's');
    #[cfg(any(rpass3, rpass4))]
    assert_eq!(edited::SAME_ALLOC_OFFSET, 0);
}
