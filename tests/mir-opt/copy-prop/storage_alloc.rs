//@ test-mir-pass: CopyProp

#![crate_type = "lib"]
#![feature(custom_mir, core_intrinsics)]
#![allow(internal_features)]

use std::intrinsics::mir::*;

// StorageAllocs for locals that are never borrowed are removed.
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn never_borrowed() -> u8 {
    // CHECK-LABEL: fn never_borrowed(
    // CHECK: bb0: {
    // CHECK-NEXT: StorageLive([[SOURCE:_[0-9]+]]);
    // CHECK-NEXT: StorageAlloc([[SOURCE]]);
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
            StorageAlloc(x);
            x = 42;
            y = x;
            RET = y + 1;
            StorageDead(x);
            StorageDead(y);
            Return()
        }
    }
}

// StorageAlloc for borrowed local is preserved.
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn borrowed(p: *mut &u8) -> u8 {
    // CHECK-LABEL: fn borrowed(
    // CHECK: bb0: {
    // CHECK-NEXT: StorageLive([[X:_[0-9]+]]);
    // CHECK-NEXT: StorageAlloc([[X]]);
    // CHECK-NEXT: [[X]] = const 13_u8;
    // CHECK-NEXT: (*_1) = &[[X]]
    // CHECK-NEXT: _0 = Add(copy [[X]], const 2_u8);
    // CHECK-NEXT: StorageDead([[X]]);
    // CHECK-NEXT: return;
    mir! {
        let x: u8;
        let y: u8;
        {
            StorageLive(x);
            StorageAlloc(x);
            x = 13;
            StorageLive(y);
            StorageAlloc(y);
            *p = &x;
            y = x;
            RET = y + 2;
            StorageDead(y);
            StorageDead(x);
            Return()
        }
    }
}

// StorageAlloc for borrowed local is preserved.
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn borrowed_ret(p: *mut &u32) -> u32 {
    // CHECK-LABEL: fn borrowed_ret(
    // CHECK: bb0: {
    // CHECK-NEXT: _0 = const 11_u32;
    // CHECK-NEXT:  StorageAlloc(_0)
    // CHECK-NEXT: (*_1) = &_0;
    // CHECK-NEXT: return;
    mir! {
        let x: u32;
        {
            StorageLive(x);
            StorageAlloc(x);
            RET = 11;
            StorageAlloc(RET);
            *p = &RET;
            x = RET;
            StorageDead(x);
            Return()
        }
    }
}

// StorageAlloc for borrowed local is preserved.
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn borrowed_renamed_to_ret(p: *mut &u16) -> u16 {
    // CHECK-LABEL: fn borrowed_renamed_to_ret(
    // CHECK: bb0: {
    // CHECK-NEXT: _0 = const 7_u16;
    // CHECK-NEXT:  StorageAlloc(_0)
    // CHECK-NEXT: (*_1) = &_0;
    // CHECK-NEXT: return;
    mir! {
        let x: u16;
        {
            StorageLive(x);
            StorageAlloc(x);
            x = 7;
            StorageAlloc(RET);
            *p = &x;
            RET = x;
            StorageDead(x);
            Return()
        }
    }
}
