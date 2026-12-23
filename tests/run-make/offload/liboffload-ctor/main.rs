#![feature(gpu_offload)]

pub fn kernel() {}

fn main() {
    core::offload::offload!(kernel = kernel, args = ());
}

// CHECK-DAG: @.rust_offload.queue = internal global ptr null
// CHECK-DAG: @.rust_offload.device = internal global ptr null
// CHECK-DAG: @.rust_offload.device_image = internal unnamed_addr constant [8 x i8] c"1337H4CK"
// CHECK-DAG: @llvm.global_ctors = {{.*}} { i32 101, ptr @.rust_offload.ctor, ptr null }

// CHECK-LABEL: define internal void @.rust_offload.ctor()
// CHECK-NEXT: entry:
// CHECK-NEXT: %[[INIT:[0-9]+]] = call ptr @olInit(ptr null)
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[INIT]])
// CHECK-NEXT: %[[ITERATE:[0-9]+]] = call ptr @olIterateDevices(ptr @.rust_offload.select_device, ptr null)
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[ITERATE]])
// CHECK-NEXT: %[[DEVICE:[0-9]+]] = load ptr, ptr @.rust_offload.device
// CHECK-NEXT: %[[PROGRAM_SLOT:[0-9]+]] = alloca ptr
// CHECK-NEXT: %[[PROGRAM:[0-9]+]] = call ptr @olCreateProgram(ptr %[[DEVICE]], ptr @.rust_offload.device_image, i64 8, ptr %[[PROGRAM_SLOT]])
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[PROGRAM]])
// CHECK-NEXT: %[[QUEUE:[0-9]+]] = call ptr @olCreateQueue(ptr %[[DEVICE]], ptr @.rust_offload.queue)
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[QUEUE]])
// CHECK-NEXT: %[[PROGRAM_HANDLE:[0-9]+]] = load ptr, ptr %[[PROGRAM_SLOT]]
// CHECK-NEXT: %[[SYMBOL:[0-9]+]] = call ptr @olGetSymbol(ptr %[[PROGRAM_HANDLE]], ptr @.offloading.entry_name.[[KERNEL:[^,]+]], i32 0, ptr @.[[KERNEL]].region_id)
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[SYMBOL]])
// CHECK-NEXT: call i32 @atexit(ptr @.rust_offload.cleanup)
// CHECK-NEXT: ret void

// CHECK-LABEL: define internal zeroext i1 @.rust_offload.select_device(ptr %0, ptr %1)
// CHECK-NEXT: entry:
// CHECK-NEXT: %[[VALID_SLOT:[0-9]+]] = alloca i8
// CHECK-NEXT: %[[IS_VALID_BINARY:[0-9]+]] = call ptr @olIsValidBinary(ptr %0, ptr @.rust_offload.device_image, i64 8, ptr %[[VALID_SLOT]])
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[IS_VALID_BINARY]])
// CHECK-NEXT: %[[VALID:[0-9]+]] = load i8, ptr %[[VALID_SLOT]]
// CHECK-NEXT: %[[IS_VALID:[0-9]+]] = icmp ne i8 %[[VALID]], 0
// CHECK-NEXT: br i1 %[[IS_VALID]], label %found, label %next
// CHECK: found:
// CHECK-NEXT: store ptr %0, ptr @.rust_offload.device
// CHECK-NEXT: ret i1 false
// CHECK: next:
// CHECK-NEXT: ret i1 true

// CHECK-LABEL: define internal void @.rust_offload.cleanup()
// CHECK-NEXT: entry:
// CHECK-NEXT: %[[SHUTDOWN:[0-9]+]] = call ptr @olShutDown()
// CHECK-NEXT: call void @.rust_offload.check(ptr %[[SHUTDOWN]])
// CHECK-NEXT: ret void
