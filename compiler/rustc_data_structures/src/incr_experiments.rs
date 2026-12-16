//! Switches of the incremental compilation experiments. They are set from the session's `-Z`
//! options when it is created, and are off until then, so that they can also be read where no
//! `Session` is at hand (the dep graph, hygiene).

use std::sync::atomic::{AtomicU32, Ordering};

pub const RELATIVE_EXPN_HASH: u32 = 1 << 0;

static FLAGS: AtomicU32 = AtomicU32::new(0);

pub fn set(flags: u32) {
    FLAGS.store(flags, Ordering::Relaxed);
}

#[inline]
fn enabled(flag: u32) -> bool {
    FLAGS.load(Ordering::Relaxed) & flag != 0
}

#[inline]
pub fn relative_expn_hash() -> bool {
    enabled(RELATIVE_EXPN_HASH)
}
