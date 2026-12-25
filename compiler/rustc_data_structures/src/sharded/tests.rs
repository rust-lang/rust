use std::borrow::Borrow;
use std::cell::Cell;
use std::hash::{Hash, Hasher};

use super::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PtrKey<'a, T> {
    value: &'a T,
    allow_hash: &'a Cell<bool>,
}

impl<'a, T> Borrow<T> for PtrKey<'a, T> {
    fn borrow(&self) -> &T {
        self.value
    }
}

impl<'a, T: Hash> Hash for PtrKey<'a, T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        assert!(self.allow_hash.get(), "rehash must not hash stored keys");
        self.value.hash(state);
    }
}

impl<'a, T> IntoPointer for PtrKey<'a, T> {
    fn into_pointer(&self) -> *const () {
        std::ptr::from_ref(self.value).cast()
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct Colliding(u32);

impl Hash for Colliding {
    fn hash<H: Hasher>(&self, state: &mut H) {
        0u64.hash(state);
    }
}

#[test]
fn pack_and_expand_hash() {
    for h in [0u64, 1, u32::MAX as u64, u64::MAX, 0xfe23_4567_89ab_cdef] {
        let packed = pack_intern_hash(h);
        let expanded = expand_intern_hash(packed);
        if cfg!(target_pointer_width = "64") {
            assert_eq!(expanded >> 57, h >> 57);
            assert_eq!(expanded & ((1 << 25) - 1), h & ((1 << 25) - 1));
            assert_eq!(pack_intern_hash(expanded), packed);
        } else {
            assert_eq!(expanded, packed as u64);
        }
    }
}

#[test]
fn sharded_interner_rehash_and_collisions() {
    // `cargo test` runs tests in parallel, so thread-safe mode is required process-wide.
    crate::sync::set_dyn_thread_safe_mode(true);

    let allow_hash = Cell::new(false);
    let key = |value| PtrKey { value, allow_hash: &allow_hash };
    let values: Vec<u32> = (0..1024).collect();
    let interner: ShardedInterner<PtrKey<'_, u32>> = ShardedInterner::with_capacity(4);
    for v in &values {
        assert_eq!(interner.intern(*v, |_| key(v)).value, v);
    }
    assert_eq!(interner.len(), values.len());

    allow_hash.set(true);
    for v in &values {
        let k = interner.intern_ref(v, |_| panic!("must hit existing entry"));
        assert_eq!(k.into_pointer(), key(v).into_pointer());
        assert!(interner.contains_pointer_to(&key(v)));
    }
    assert!(!interner.contains_pointer_to(&key(&42u32)));

    let mut seen = Vec::new();
    interner.for_each(|k| seen.push(*k.value));
    seen.sort_unstable();
    assert_eq!(seen, values);

    let colliding: Vec<Colliding> = (0..32).map(Colliding).collect();
    let c_key = |value| PtrKey { value, allow_hash: &allow_hash };
    let c_interner: ShardedInterner<PtrKey<'_, Colliding>> = ShardedInterner::with_capacity(4);
    for v in &colliding {
        assert_eq!(c_interner.intern_ref(v, c_key).value.0, v.0);
    }
    for v in &colliding {
        assert!(c_interner.contains_pointer_to(&c_key(v)));
    }
}
