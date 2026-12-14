//@ add-minicore
//@ compile-flags: --target aarch64-apple-darwin -Zmerge-functions=disabled
//@ needs-llvm-components: aarch64

#![feature(no_core)]
#![no_core]
#![crate_type = "lib"]

extern crate minicore;
use minicore::MaybeUninit;

#[repr(transparent)]
pub struct TransparentBool(bool);

#[repr(C)]
pub union BoolUnion {
    value: bool,
}

pub union NestedBoolUnion {
    value: bool,
    maybe: MaybeUninit<bool>,
}

// CHECK-LABEL: define{{.*}} zeroext i1 @plain_bool(i1{{[^,]*}} zeroext %
#[unsafe(no_mangle)]
pub extern "C" fn plain_bool(value: bool) -> bool {
    value
}

// CHECK-LABEL: define{{.*}} zeroext i1 @transparent_bool(i1{{[^,]*}} zeroext %
#[unsafe(no_mangle)]
pub extern "C" fn transparent_bool(value: TransparentBool) -> TransparentBool {
    value
}

// A union scalar occupies a whole byte, even when its member is a bool.
// CHECK-LABEL: define{{.*}} zeroext i8 @maybe_uninit_bool(i8{{[^,]*}} zeroext %
#[unsafe(no_mangle)]
pub extern "C" fn maybe_uninit_bool(value: MaybeUninit<bool>) -> MaybeUninit<bool> {
    value
}

// CHECK-LABEL: define{{.*}} i64 @union_bool(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn union_bool(value: BoolUnion) -> BoolUnion {
    value
}

// CHECK-LABEL: define{{.*}} zeroext i8 @nested_union_bool(i8{{[^,]*}} zeroext %
#[unsafe(no_mangle)]
pub extern "C" fn nested_union_bool(value: NestedBoolUnion) -> NestedBoolUnion {
    value
}
