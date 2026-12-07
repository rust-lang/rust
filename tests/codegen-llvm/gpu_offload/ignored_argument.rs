//@ compile-flags: -Zoffload=Test -Zunstable-options -Clto=fat -Copt-level=1
//@ no-prefer-dynamic
//@ needs-offload

// A zero-sized argument is passed with `PassMode::Ignore`, so it adds no metadata entry and no
// value to the argument list, but it still occupies a field in the argument tuple. The metadata
// arrays are built by walking the ABI arguments in order, appending one entry per argument and
// two for a `Pair`; the tuple field index is simply the ABI argument position.
//
// `zst_first` puts the unit argument before everything else, where the pre-fix counter read past
// the end of the metadata arrays.
//
// `zst_middle` puts it behind a scalar and ahead of a slice, so the shift happens after some
// entries are already built. Both orderings crashed before the fix; this one checks that the
// arguments after the unit still receive their own entry.

#![feature(gpu_offload)]
#![no_main]

#[unsafe(no_mangle)]
pub fn main() {
    let out = [0_u32; 4];
    let rate = core::hint::black_box(11_u32);
    core::offload::offload! {
        kernel = zst_first,
        args = ((), rate, &out[..]),
    }
    core::offload::offload! {
        kernel = zst_middle,
        args = (rate, (), &out[..]),
    }
}

fn zst_first(_: (), _: u32, _: &[u32]) {}
fn zst_middle(_: u32, _: (), _: &[u32]) {}

// Three slots per kernel: the scalar and the slice's pointer and length. The unit argument adds
// none, so both kernels produce the same arrays. A shared reference is only transferred to the
// device, so the end mapper receives no flags at all.
// CHECK-DAG: @.offload_sizes.[[K1:[^ ]*zst_first]] = private unnamed_addr constant [3 x i64] [i64 4, i64 0, i64 8]
// CHECK-DAG: @.offload_maptypes.[[K1]].begin = private unnamed_addr constant [3 x i64] [i64 768, i64 1, i64 768]
// CHECK-DAG: @.offload_maptypes.[[K1]].kernel = private unnamed_addr constant [3 x i64] [i64 800, i64 32, i64 800]
// CHECK-DAG: @.offload_maptypes.[[K1]].end = private unnamed_addr constant [3 x i64] zeroinitializer
// CHECK-DAG: @.offload_sizes.[[K2:[^ ]*zst_middle]] = private unnamed_addr constant [3 x i64] [i64 4, i64 0, i64 8]
// CHECK-DAG: @.offload_maptypes.[[K2]].begin = private unnamed_addr constant [3 x i64] [i64 768, i64 1, i64 768]
// CHECK-DAG: @.offload_maptypes.[[K2]].kernel = private unnamed_addr constant [3 x i64] [i64 800, i64 32, i64 800]
// CHECK-DAG: @.offload_maptypes.[[K2]].end = private unnamed_addr constant [3 x i64] zeroinitializer

// CHECK-LABEL: define{{( dso_local)?}} void @main()
// CHECK: call void @__tgt_target_data_begin_mapper({{.*}}i32 3,
// CHECK: call i32 @__tgt_target_kernel(
// CHECK: call void @__tgt_target_data_end_mapper({{.*}}i32 3,
// CHECK: call void @__tgt_target_data_begin_mapper({{.*}}i32 3,
// CHECK: call i32 @__tgt_target_kernel(
// CHECK: call void @__tgt_target_data_end_mapper({{.*}}i32 3,
