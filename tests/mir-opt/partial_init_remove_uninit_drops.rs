//@ compile-flags: -C panic=abort
//@ test-mir-pass: RemoveUninitDrops
// Enable const_precise_live_drops so RemoveUninitDrops runs on these functions.
#![feature(partial_init_locals, const_precise_live_drops)]
#![crate_type = "lib"]

// Check uninitialized drop removal for partially initialized tuple locals.

struct Droppy;

impl Drop for Droppy {
    fn drop(&mut self) {}
}

// EMIT_MIR partial_init_remove_uninit_drops.keep_partial_drop.RemoveUninitDrops.diff
pub fn keep_partial_drop() {
    // CHECK-LABEL: fn keep_partial_drop(
    // CHECK: debug pair => [[pair:_.*]];
    // CHECK: drop(([[pair]].0: Droppy))
    let mut pair: (Droppy, u32);
    pair.0 = Droppy;
}

// EMIT_MIR partial_init_remove_uninit_drops.remove_copy_only_drop.RemoveUninitDrops.diff
pub fn remove_copy_only_drop() -> u32 {
    // CHECK-LABEL: fn remove_copy_only_drop(
    // CHECK: debug pair => [[pair:_.*]];
    // CHECK-NOT: drop(
    // CHECK: return;
    let mut pair: (Droppy, u32);
    pair.1 = 1;
    pair.1
}
