//@ compile-flags: -Zoffload=Host,LibOffload -Zunstable-options -C opt-level=3 -Clto=fat
//@ no-prefer-dynamic
//@ needs-offload

// This test is verifying that the kernel region is a global ptr
// this will be used to resolve the address of the ol* call

#![feature(gpu_offload)]
#![feature(rustc_attrs)]
#![no_main]

pub fn kernel() {}

#[unsafe(no_mangle)]
fn main() {
    // Every launch size field gets a distinct value, so a swapped or missing field is caught.
    core::offload::offload!(
        kernel = kernel,
        workgroup_dim = [2, 3, 4],
        thread_dim = [5, 6, 7],
        dyn_cache = 8,
        args = (),
    );
}

// CHECK-DAG: @.[[K:[^ ]*kernel]].region_id = internal global ptr null
// CHECK-DAG: @.rust_offload.queue = internal global ptr null
// CHECK-DAG: @.rust_offload.device = internal global ptr null

// CHECK-LABEL: define{{.*}}void @main()
// CHECK: %[[SIZE_ARGS:[0-9]+]] = alloca [40 x i8], align 8
// CHECK: %[[QUEUE:.*]] = load ptr, ptr @.rust_offload.queue
// CHECK: %[[DEVICE:.*]] = load ptr, ptr @.rust_offload.device
// CHECK: %[[KERNEL:.*]] = load ptr, ptr @.[[K]].region_id

// Dimensions = 3, NumGroups = workgroup_dim, GroupSize = thread_dim, DynSharedMemory = dyn_cache.
// CHECK: store i64 3, ptr %[[SIZE_ARGS]], align 8
// CHECK: %[[AT_8:[0-9]+]] = getelementptr inbounds{{.*}} i8, ptr %[[SIZE_ARGS]], i64 8
// CHECK: store <4 x i32> <i32 2, i32 3, i32 4, i32 5>, ptr %[[AT_8]]
// CHECK: %[[AT_24:[0-9]+]] = getelementptr inbounds{{.*}} i8, ptr %[[SIZE_ARGS]], i64 24
// CHECK: store i32 6, ptr %[[AT_24]]
// CHECK: %[[AT_28:[0-9]+]] = getelementptr inbounds{{.*}} i8, ptr %[[SIZE_ARGS]], i64 28
// CHECK: store i32 7, ptr %[[AT_28]]
// CHECK: %[[AT_32:[0-9]+]] = getelementptr inbounds{{.*}} i8, ptr %[[SIZE_ARGS]], i64 32
// CHECK: store i64 8, ptr %[[AT_32]], align 8

// CHECK: %[[LAUNCHED:.*]] = call ptr @olLaunchKernel(ptr %[[QUEUE]], ptr %[[DEVICE]], ptr %[[KERNEL]], ptr {{.*}}%[[SIZE_ARGS]], ptr null, i64 0, ptr null, ptr null)
// CHECK: call void @.rust_offload.check(ptr %[[LAUNCHED]])
// CHECK: %[[SYNCED:.*]] = call ptr @olSyncQueue(ptr %[[QUEUE]])
// CHECK: call void @.rust_offload.check(ptr %[[SYNCED]])
