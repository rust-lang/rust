use std::hash::Hash;

use crate::data_structures::{HashMap, HashSet};

const DEFAULT_CACHE_CUTOFF: u32 = 32;

pub(crate) mod aliases {
    use super::*;

    /// Starts caching very early.
    pub type SbbDelayedMap<K, V> = DelayedMap<K, V, 32>;

    /// Is always a bit late at caching but vaguely acceptable.
    pub type SncfDelayedMap<K, V> = DelayedMap<K, V, 256>;

    /// Caches as late as possible.
    pub type DbDelayedMap<K, V> = DelayedMap<K, V, 2048>;

    /// Starts caching very early.
    pub type SbbDelayedSet<K> = DelayedSet<K, 32>;

    /// Is always a bit late at caching but vaguely acceptable.
    pub type SncfDelayedSet<K> = DelayedSet<K, 256>;

    /// Caches as late as possible.
    pub type DbDelayedSet<K> = DelayedSet<K, 2048>;
}

/// A hashmap which only starts hashing after ignoring the first few inputs.
///
/// This is used in type folders as in nearly all cases caching is not worth it
/// as nearly all folded types are tiny. However, there are very rare incredibly
/// large types for which caching is necessary to avoid hangs.
///
/// The default cutoff value should be fine for most situations. Unless you have
/// a good reason to use a specific value, use one of the type aliases of this
/// type:
///
/// - [`SbbDelayedMap`]
/// - [`SncfDelayedMap`]
/// - [`DbDelayedMap`]
#[derive(Debug)]
pub struct DelayedMap<K, V, const CUTOFF: u32 = DEFAULT_CACHE_CUTOFF> {
    cache: HashMap<K, V>,
    count: u32,
}

impl<K, V, const CUTOFF: u32> Default for DelayedMap<K, V, CUTOFF> {
    fn default() -> Self {
        DelayedMap { cache: Default::default(), count: 0 }
    }
}

impl<K: Hash + Eq, V, const CUTOFF: u32> DelayedMap<K, V, CUTOFF> {
    #[inline]
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    #[inline(always)]
    pub fn insert(&mut self, key: K, value: V) -> bool {
        if self.count >= CUTOFF {
            self.cold_insert(key, value)
        } else {
            self.count += 1;
            true
        }
    }

    #[cold]
    #[inline(never)]
    fn cold_insert(&mut self, key: K, value: V) -> bool {
        self.cache.insert(key, value).is_none()
    }

    #[inline(always)]
    pub fn get(&self, key: &K) -> Option<&V> {
        if self.cache.is_empty() { None } else { self.cold_get(key) }
    }

    #[cold]
    #[inline(never)]
    fn cold_get(&self, key: &K) -> Option<&V> {
        self.cache.get(key)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.cache.clear();
        self.count = 0;
    }
}

/// A hashmap which only starts hashing after ignoring the first few inputs.
///
/// This is used in type folders as in nearly all cases caching is not worth it
/// as nearly all folded types are tiny. However, there are very rare incredibly
/// large types for which caching is necessary to avoid hangs.
///
/// The default cutoff value should be fine for most situations. Unless you have
/// a good reason to use a specific value, use one of the type aliases of this
/// type:
///
/// - [`SbbDelayedSet`]
/// - [`SncfDelayedSet`]
/// - [`DbDelayedSet`]
#[derive(Debug)]
pub struct DelayedSet<T, const CUTOFF: u32 = DEFAULT_CACHE_CUTOFF> {
    cache: HashSet<T>,
    count: u32,
}

impl<T, const CUTOFF: u32> Default for DelayedSet<T, CUTOFF> {
    fn default() -> Self {
        DelayedSet { cache: Default::default(), count: 0 }
    }
}

impl<T: Hash + Eq, const CUTOFF: u32> DelayedSet<T, CUTOFF> {
    #[inline(always)]
    pub fn insert(&mut self, value: T) -> bool {
        if self.count >= CUTOFF {
            self.cold_insert(value)
        } else {
            self.count += 1;
            true
        }
    }

    #[cold]
    #[inline(never)]
    fn cold_insert(&mut self, value: T) -> bool {
        self.cache.insert(value)
    }

    #[inline(always)]
    pub fn contains(&self, value: &T) -> bool {
        !self.cache.is_empty() && self.cold_contains(value)
    }

    #[cold]
    #[inline(never)]
    fn cold_contains(&self, value: &T) -> bool {
        self.cache.contains(value)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.cache.clear();
        self.count = 0;
    }
}
