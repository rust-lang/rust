//@ add-minicore
//@ compile-flags: -Cno-prepopulate-passes --target aarch64-unknown-linux-gnu
//@ needs-llvm-components: aarch64

#![feature(no_core, repr_simd, rustc_attrs)]
#![crate_type = "lib"]
#![no_core]
#![allow(improper_ctypes_definitions, improper_ctypes_definitions)]

extern crate minicore;

#[repr(C)]
pub union Homogeneous {
    f: f64,
    g: f64,
}

// CHECK: define{{.*}} @homogeneous([1 x double] %
#[unsafe(no_mangle)]
pub extern "C" fn homogeneous(_: Homogeneous) {}

#[repr(C)]
pub union Mixed {
    f: f64,
    i: u64,
}

// CHECK: define{{.*}} @mixed(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn mixed(_: Mixed) {}

#[repr(transparent)]
pub struct WrappedArray([f64; 2]);

// CHECK: define{{.*}} @wrapped_array([2 x double] %
#[unsafe(no_mangle)]
pub extern "C" fn wrapped_array(_: WrappedArray) {}

#[repr(C, u64)]
pub enum Tagged {
    Float(f64),
    Integer(u64),
}

// CHECK: define{{.*}} @tagged([2 x i64] %
#[unsafe(no_mangle)]
pub extern "C" fn tagged(_: Tagged) {}

#[repr(C, u64)]
pub enum TaggedFloats {
    Float(f64),
    OtherFloat(f64),
}

// The integer tag keeps this from being a homogeneous floating-point aggregate.
// CHECK-LABEL: define{{.*}} [2 x i64] @tagged_floats([2 x i64] %
#[unsafe(no_mangle)]
pub extern "C" fn tagged_floats(value: TaggedFloats) -> TaggedFloats {
    value
}

#[repr(C, u8)]
pub enum CTagged {
    Small([u8; 3]),
    Wide(u16),
}

#[repr(u8)]
pub enum PrimitiveTagged {
    Small([u8; 3]),
    Wide(u16),
}

// The C representation pads the tag to the alignment of the payload union.
// CHECK-LABEL: define{{.*}} i64 @c_tagged(i64 %
// CHECK: call void @llvm.memcpy{{.*}}i64 6, i1 false)
#[unsafe(no_mangle)]
pub extern "C" fn c_tagged(value: CTagged) -> CTagged {
    value
}

// CHECK-LABEL: define{{.*}} i64 @primitive_tagged(i64 %
// CHECK: call void @llvm.memcpy{{.*}}i64 4, i1 false)
#[unsafe(no_mangle)]
pub extern "C" fn primitive_tagged(value: PrimitiveTagged) -> PrimitiveTagged {
    value
}

#[repr(u8)]
pub enum Fieldless {
    First,
    Second,
}

// CHECK-LABEL: define{{.*}} i8 @fieldless(i8{{[^%]*}}%
#[unsafe(no_mangle)]
pub extern "C" fn fieldless(value: Fieldless) -> Fieldless {
    value
}

pub enum Niche {
    Empty,
    Data(&'static u8, f32),
}

// CHECK-LABEL: define{{.*}} [2 x i64] @niche([2 x i64] %
#[unsafe(no_mangle)]
pub extern "C" fn niche(value: Niche) -> Niche {
    value
}

#[repr(transparent)]
pub struct TransparentFloat(f64);

// CHECK-LABEL: define{{.*}} double @transparent_float(double{{( noundef)?}} %
#[unsafe(no_mangle)]
pub extern "C" fn transparent_float(value: TransparentFloat) -> TransparentFloat {
    value
}

#[repr(C)]
pub struct FloatRecord {
    value: f64,
}

// CHECK-LABEL: define{{.*}} [1 x double] @float_record([1 x double] %
#[unsafe(no_mangle)]
pub extern "C" fn float_record(value: FloatRecord) -> FloatRecord {
    value
}

#[repr(C)]
pub struct FloatPair {
    first: f64,
    second: f64,
}

// CHECK-LABEL: define{{.*}} [2 x double] @float_pair([2 x double] %
#[unsafe(no_mangle)]
pub extern "C" fn float_pair(value: FloatPair) -> FloatPair {
    value
}

#[repr(C)]
pub struct FourFloats([f64; 4]);

// CHECK-LABEL: define{{.*}} [4 x double] @four_floats([4 x double] %
#[unsafe(no_mangle)]
pub extern "C" fn four_floats(value: FourFloats) -> FourFloats {
    value
}

#[repr(C)]
pub struct FiveFloats([f64; 5]);

// CHECK-LABEL: define{{.*}} void @five_floats(ptr{{[^,]*}}sret([40 x i8]){{[^,]*}}, ptr
#[unsafe(no_mangle)]
pub extern "C" fn five_floats(value: FiveFloats) -> FiveFloats {
    value
}

#[repr(C)]
pub struct FloatWithZst {
    value: f32,
    zst: [u8; 0],
}

// CHECK-LABEL: define{{.*}} [1 x float] @float_with_zst([1 x float] %
#[unsafe(no_mangle)]
pub extern "C" fn float_with_zst(value: FloatWithZst) -> FloatWithZst {
    value
}

#[repr(C)]
pub struct FloatsWithTrivialFields {
    first: f32,
    marker: [(); 2],
    second: f32,
}

// CHECK-LABEL: define{{.*}} [2 x float] @floats_with_trivial_fields([2 x float] %{{[^,)]+}})
#[unsafe(no_mangle)]
pub extern "C" fn floats_with_trivial_fields(
    _: (),
    value: FloatsWithTrivialFields,
) -> FloatsWithTrivialFields {
    value
}

#[repr(C)]
pub struct FloatWithAlignedZst {
    value: f32,
    zst: [u64; 0],
}

// CHECK-LABEL: define{{.*}} i64 @float_with_aligned_zst(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn float_with_aligned_zst(value: FloatWithAlignedZst) -> FloatWithAlignedZst {
    value
}

#[repr(C, align(8))]
pub struct PaddedFloat(f32);

// CHECK-LABEL: define{{.*}} i64 @padded_float(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn padded_float(value: PaddedFloat) -> PaddedFloat {
    value
}

#[repr(C)]
pub struct BoolPair {
    first: bool,
    second: bool,
}

// CHECK-LABEL: define{{.*}} i64 @bool_pair(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn bool_pair(value: BoolPair) -> BoolPair {
    value
}

#[repr(C)]
pub struct AlignedInteger(u128);

// CHECK-LABEL: define{{.*}} [2 x i64] @aligned_integer(i128 %
#[unsafe(no_mangle)]
pub extern "C" fn aligned_integer(value: AlignedInteger) -> AlignedInteger {
    value
}

#[repr(simd)]
pub struct Vector32([i16; 2]);

#[repr(simd)]
pub struct Vector64([f32; 2]);

#[repr(simd)]
pub struct Vector128([f32; 4]);

#[repr(C)]
pub struct Vector32Pair([Vector32; 2]);

// CHECK-LABEL: define{{.*}} i64 @vector32_pair(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn vector32_pair(value: Vector32Pair) -> Vector32Pair {
    value
}

#[repr(C)]
pub struct Vector64Pair([Vector64; 2]);

// CHECK-LABEL: define{{.*}} [2 x <2 x float>] @vector64_pair([2 x <2 x float>] %
#[unsafe(no_mangle)]
pub extern "C" fn vector64_pair(value: Vector64Pair) -> Vector64Pair {
    value
}

#[repr(C)]
pub struct Vector128Pair([Vector128; 2]);

// CHECK-LABEL: define{{.*}} [2 x <4 x float>] @vector128_pair([2 x <4 x float>] %
#[unsafe(no_mangle)]
pub extern "C" fn vector128_pair(value: Vector128Pair) -> Vector128Pair {
    value
}

pub struct Example {
    a: f32,
    b: [f32; 2],
}

// CHECK-LABEL: define{{.*}} float @sum([2 x i64]
#[unsafe(no_mangle)]
pub extern "C" fn sum(x: Example) -> f32 {
    x.a
}

#[repr(simd)]
#[rustc_pass_indirectly_in_non_rustic_abis]
pub struct V([f32; 4]);

// CHECK-LABEL: define{{.*}} void @take(ptr{{[^,]*}}align 16
#[unsafe(no_mangle)]
pub extern "C" fn take(_: V) {}

#[repr(transparent)]
pub struct WrappedV(V);

// CHECK-LABEL: define{{.*}} void @take_wrapped(ptr{{[^,]*}}align 16
#[unsafe(no_mangle)]
pub extern "C" fn take_wrapped(_: WrappedV) {}

#[repr(C)]
#[repr(align(32))]
struct ZstAlign32 {}

#[repr(C)]
struct Foo {
    foo: i32,
    a: ZstAlign32,
}

// Ensure that `Foo` is passed by pointer aligned to 32 bytes
// CHECK-LABEL: define{{.*}} i32 @take_foo(ptr{{[^,]*}}align 32
#[unsafe(no_mangle)]
pub extern "C" fn take_foo(b: Foo) -> i32 {
    b.foo
}

#[repr(C)]
struct ZstNoSize {}

#[repr(C)]
struct Bar {
    foo: i32,
    a: ZstNoSize,
}

// CHECK-LABEL: define{{.*}} i32 @take_bar(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn take_bar(b: Bar) -> i32 {
    b.foo
}

pub struct Zst1 {
    marker: (),
    x: f32,
    y: f32,
}

// CHECK-LABEL: define{{.*}} @hfa_zst1([2 x float] %
#[unsafe(no_mangle)]
pub extern "C" fn hfa_zst1(_: Zst1) {}

#[repr(C)]
pub struct NeverType {
    x: u64,
    marker: !,
}

// CHECK-LABEL: define{{.*}} @with_never(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn with_never(_: NeverType) {}

pub enum Empty {}

#[repr(C)]
pub struct WithEmptyEnum(u64, Empty);

// CHECK-LABEL: define{{.*}} @with_empty_enum(i64 %
#[unsafe(no_mangle)]
pub extern "C" fn with_empty_enum(_: WithEmptyEnum) {}
