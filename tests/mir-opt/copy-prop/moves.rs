//@ test-mir-pass: CopyProp
//@ compile-flags: -Zmir-move-elimination

#![crate_type = "lib"]
#![feature(custom_mir, core_intrinsics)]
#![allow(internal_features)]

use std::intrinsics::mir::*;
use std::mem::*;

/// Moves are preserved when locals are defined by move.
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn moved<T: Copy>(x: T) -> T {
    // CHECK-LABEL: fn moved(
    // CHECK: bb0: {
    // CHECK-NEXT: _0 = move _1;
    // CHECK-NEXT: ret
    mir! {
        let y: T;
        let z: T;
        {
            y = Move(x);
            z = Move(y);
            RET = Move(z);
            Return()
        }
    }
}

/// Moves are turned into copy when any local is defined by copy.
#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn copied(x1: u32) -> u32 {
    // CHECK-LABEL: fn copied(
    // CHECK: bb0: {
    // CHECK-NEXT: [[Y:_[0-9]+]] = Add(copy [[X:_[0-9]+]], const 1_u32);
    // CHECK-NEXT: _0 = Add(copy [[Y]], const 2_u32);
    // CHECK-NEXT: ret
    mir! {
        let x2: u32;
        let x3: u32;
        let y1: u32;
        let y2: u32;
        let y3: u32;
        {
            x2 = x1;
            x3 = Move(x2);
            y1 = Move(x3) + 1;
            y2 = y1;
            y3 = Move(y2);
            RET = Move(y3) + 2;
            Return()
        }
    }
}

#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn storage_alloc_copy<T: Copy>(a: T) -> T {
    // CHECK-LABEL: fn storage_alloc_copy(
    // CHECK: bb0: {
    // CHECK-NEXT: _0 = copy _1;
    // CHECK-NEXT: ret
    mir! {
        let b: T;
        {
            StorageAlloc(b);
            b = Move(a);
            RET = Move(b);
            Return()
        }
    }
}

#[inline(never)]
fn f<T: Copy>(_: T, _: T) {}

#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn storage_alloc_uninit<T: Copy>() {
    // CHECK-LABEL: fn storage_alloc_uninit(
    // CHECK: bb0: {
    // CHECK-NEXT: _1 = const
    // CHECK-NEXT: _0 = f::<std::mem::MaybeUninit<T>>(copy _1, copy _1)
    mir! {
        let _1: MaybeUninit<T>;
        let _2: MaybeUninit<T>;
        let _3: MaybeUninit<T>;
        {
            _1 = const { MaybeUninit::uninit() };
            _2 = Move(_1);
            StorageAlloc(_1);
            _3 = Move(_1);
            Call(RET = f(Move(_2), Move(_3)), ReturnTo(bb1), UnwindUnreachable())
        }
        bb1 = {
            Return()
        }
    }
}

#[custom_mir(dialect = "runtime", phase = "post-cleanup")]
pub fn moved_within_each_class(p: &mut u32) {
    // CHECK-LABEL: fn moved_within_each_class(
    // CHECK: bb0: {
    // CHECK-NEXT: [[X:_[0-9]+]] = const 1_u32;
    // CHECK-NEXT: [[Y:_[0-9]+]] = copy [[X]];
    // CHECK-NEXT: (*_1) = move [[X]];
    // CHECK-NEXT: (*_1) = move [[Y]];
    // CHECK-NEXT: ret
    mir! {
        let x1: u32;
        let y1: u32;
        let x2: u32;
        let y2: u32;
        let e: &u32;
        {
            x1 = 1u32;
            e = &x1;
            // y1 = x1, does not prevent from moving,
            // since those are two different copy classes.
            y1 = x1;
            e = &y1;
            x2 = Move(x1);
            y2 = Move(y1);
            *p = Move(x2);
            *p = Move(y2);
            Return()
        }
    }
}
