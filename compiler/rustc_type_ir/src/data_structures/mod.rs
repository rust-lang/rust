pub use ena::unify::{NoError, UnifyKey, UnifyValue};

// Must match `rustc_data_structures::fx::FxBuildHasher` so that the collection types are identical.
type FxBuildHasher = std::hash::BuildHasherDefault<rapidhash::fast::RapidHasher<'static>>;

#[allow(rustc::default_hash_types)]
pub type HashMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
#[allow(rustc::default_hash_types)]
pub type HashSet<V> = std::collections::HashSet<V, FxBuildHasher>;
pub type IndexMap<K, V> = indexmap::IndexMap<K, V, FxBuildHasher>;
pub type IndexSet<V> = indexmap::IndexSet<V, FxBuildHasher>;

mod delayed_map;

#[cfg(feature = "nightly")]
mod impl_ {
    pub use rustc_data_structures::sso::{SsoHashMap, SsoHashSet};
}

#[cfg(not(feature = "nightly"))]
mod impl_ {
    pub use std::collections::{HashMap as SsoHashMap, HashSet as SsoHashSet};
}

pub use delayed_map::{DelayedMap, DelayedSet};
pub use impl_::*;
