//@ ignore-msvc
//@ ignore-wasm
//@ needs-unwind

//@ compile-flags: -Copt-level=3 -C no-prepopulate-passes

#![crate_type = "lib"]

struct S;

impl Drop for S {
    #[inline(never)]
    fn drop(&mut self) {}
}

#[inline(never)]
fn might_unwind() {
    if std::hint::black_box(false) {
        // We want this function lowered as if it might panic, so make sure it's not possible for
        // codegen to figure out it does or doesn't.
        panic!();
    }
}

// CHECK-LABEL: @test
#[no_mangle]
pub fn test() {
    let _s = S;
    // Check that the personality slot alloca gets a lifetime start in each cleanup block, not just
    // in the first one.
    // CHECK: [[SLOT:%[0-9]+]] = alloca [{{[0-9]+}} x i8]
    // CHECK-LABEL: cleanup:
    // CHECK: call void @llvm.lifetime.start.{{.*}}({{.*}})
    // CHECK-LABEL: cleanup1:
    // CHECK: call void @llvm.lifetime.start.{{.*}}({{.*}})
    might_unwind();
    let _t = S;
    might_unwind();
}
