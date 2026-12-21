//! Switches of the incremental compilation experiments. They are set from the session's `-Z`
//! options when it is created, and are off until then, so that they can also be read where no
//! `Session` is at hand (the dep graph, hygiene).

use std::sync::atomic::{AtomicU32, Ordering};

pub const PUSH_DEP_GRAPH: u32 = 1 << 0;
pub const DEP_GRAPH_DELTA: u32 = 1 << 1;
pub const CACHE_DELTA: u32 = 1 << 2;
pub const RELATIVE_EXPN_HASH: u32 = 1 << 3;
pub const MONO_ITEMS: u32 = 1 << 4;
pub const ITEM_CHECKS: u32 = 1 << 5;
pub const LINKED_METADATA: u32 = 1 << 6;
pub const STATS: u32 = 1 << 7;
pub const VERIFY: u32 = 1 << 8;
pub const RED_CAUSE: u32 = 1 << 9;
pub const PHASES: u32 = 1 << 10;
pub const COMPACT_CACHE: u32 = 1 << 11;
pub const COMPACT_GRAPH: u32 = 1 << 12;
pub const LATE_LINE_COLUMN: u32 = 1 << 13;
pub const CALL_SITE_PARENTS: u32 = 1 << 14;

static FLAGS: AtomicU32 = AtomicU32::new(0);

pub fn set(flags: u32) {
    FLAGS.store(flags, Ordering::Relaxed);
}

#[inline]
fn enabled(flag: u32) -> bool {
    FLAGS.load(Ordering::Relaxed) & flag != 0
}

#[inline]
pub fn push_dep_graph() -> bool {
    enabled(PUSH_DEP_GRAPH)
}

#[inline]
pub fn dep_graph_delta() -> bool {
    enabled(DEP_GRAPH_DELTA)
}

#[inline]
pub fn cache_delta() -> bool {
    enabled(CACHE_DELTA)
}

#[inline]
pub fn relative_expn_hash() -> bool {
    enabled(RELATIVE_EXPN_HASH)
}

/// Whether reads of call sites are tracked: with `-Zrelative-expn-hash`, the `ExpnHash` does not
/// change when they move.
#[inline]
pub fn call_site_parents() -> bool {
    enabled(CALL_SITE_PARENTS)
}

#[inline]
pub fn mono_items() -> bool {
    enabled(MONO_ITEMS)
}

#[inline]
pub fn item_checks() -> bool {
    enabled(ITEM_CHECKS)
}

#[inline]
pub fn linked_metadata() -> bool {
    enabled(LINKED_METADATA)
}

#[inline]
pub fn stats() -> bool {
    enabled(STATS)
}

#[inline]
pub fn verify() -> bool {
    enabled(VERIFY)
}

#[inline]
pub fn red_cause() -> bool {
    enabled(RED_CAUSE)
}

#[inline]
pub fn phases() -> bool {
    enabled(PHASES)
}

#[inline]
pub fn compact_cache() -> bool {
    enabled(COMPACT_CACHE)
}

#[inline]
pub fn compact_graph() -> bool {
    enabled(COMPACT_GRAPH)
}

#[inline]
pub fn late_line_column() -> bool {
    enabled(LATE_LINE_COLUMN)
}
