//@ test-mir-pass: CopyProp

#![crate_type = "lib"]
#![feature(custom_mir, core_intrinsics)]
#![allow(internal_features)]

use std::intrinsics::mir::*;

// StorageAlloc(y) precedes StorageLive(x). When CopyProp replaces y with x,
// it should ignore StorageAlloc(y) without extending x's storage lifetime.
// EMIT_MIR storage_alloc.before_source.CopyProp.diff
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn before_source() -> u8 {
    // CHECK-LABEL: fn before_source(
    // CHECK: bb0: {
    // CHECK-NEXT: StorageLive([[SOURCE:_[0-9]+]]);
    // CHECK-NEXT: [[SOURCE]] = const 42_u8;
    // CHECK-NEXT: _0 = Add(copy [[SOURCE]], const 1_u8);
    // CHECK-NEXT: StorageDead([[SOURCE]]);
    // CHECK-NEXT: return;
    mir! {
        let x: u8;
        let y: u8;
        {
            StorageLive(y);
            StorageAlloc(y);
            StorageLive(x);
            x = 42;
            y = x;
            RET = y + 1;
            StorageDead(x);
            StorageDead(y);
            Return()
        }
    }
}
