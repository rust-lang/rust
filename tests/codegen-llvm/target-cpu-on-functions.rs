// This test makes sure that functions get annotated with the proper
// "target-cpu" attribute in LLVM.

//@ no-prefer-dynamic
//
//@ compile-flags: -C no-prepopulate-passes -C panic=abort -C linker-plugin-lto -Cpasses=name-anon-globals

#![crate_type = "staticlib"]

// CHECK-LABEL: define {{.*}} @exported() {{.*}} #{{[0-1]}}
#[no_mangle]
pub extern "C" fn exported() {
    not_exported();
}

// CHECK-LABEL: ; target_cpu_on_functions::not_exported
// CHECK-NEXT: ; Function Attrs:
// CHECK-NEXT: define {{.*}}() {{.*}} #{{[1-2]}}
#[inline(never)]
fn not_exported() {}

// CHECK: attributes #{{[0-1]}} = {{.*}} "target-cpu"="{{.*}}"
