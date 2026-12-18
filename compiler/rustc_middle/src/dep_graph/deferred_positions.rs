//! Position reads that are not tracked in the dependency graph, but recorded for a dependency
//! task that checks them itself (`-Zincremental-patch-lines`).
//!
//! The source positions in the object file of a codegen unit only change when the code moves.
//! Instead of recompiling the codegen unit, the line numbers in its old object file are patched.
//! While a codegen unit is compiled, the definitions whose positions it reads are collected
//! here, and the next session compares their positions with the recorded ones.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_data_structures::fx::{FxHashMap, FxIndexSet};
use rustc_span::def_id::LocalDefId;

use super::TaskDepsRef;
use crate::ty::tls;

/// The definitions read by each collecting task, keyed by the address of its `TaskDeps`.
static SINKS: Mutex<Option<FxHashMap<usize, FxIndexSet<LocalDefId>>>> = Mutex::new(None);
/// The number of collecting tasks, to skip the lock in the common case.
static ACTIVE: AtomicUsize = AtomicUsize::new(0);

fn task_key(task_deps: TaskDepsRef<'_>) -> Option<usize> {
    match task_deps {
        TaskDepsRef::Allow(deps) => Some(deps as *const _ as usize),
        _ => None,
    }
}

/// Runs `f` in the current dependency task, and returns the definitions whose positions were
/// read directly in the task (not in queries it calls).
pub fn collect<R>(f: impl FnOnce() -> R) -> (R, FxIndexSet<LocalDefId>) {
    let key = tls::with_context(|icx| task_key(icx.task_deps));
    let Some(key) = key else { return (f(), Default::default()) };
    SINKS.lock().unwrap().get_or_insert_default().insert(key, Default::default());
    ACTIVE.fetch_add(1, Ordering::Relaxed);
    let r = f();
    ACTIVE.fetch_sub(1, Ordering::Relaxed);
    let defs =
        SINKS.lock().unwrap().as_mut().and_then(|sinks| sinks.remove(&key)).unwrap_or_default();
    (r, defs)
}

/// Records that the position of `def_id` was read, if the current task collects them.
/// Returns `false` if the read has to be tracked as usual.
pub fn record(icx: &tls::ImplicitCtxt<'_, '_>, def_id: LocalDefId) -> bool {
    if ACTIVE.load(Ordering::Relaxed) == 0 || icx.query.is_some() {
        return false;
    }
    let Some(key) = task_key(icx.task_deps) else { return false };
    match SINKS.lock().unwrap().as_mut().and_then(|sinks| sinks.get_mut(&key)) {
        Some(defs) => {
            defs.insert(def_id);
            true
        }
        None => false,
    }
}
