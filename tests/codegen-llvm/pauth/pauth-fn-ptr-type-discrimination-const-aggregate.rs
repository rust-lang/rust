// ignore-tidy-file-linelength
//@ add-minicore
// Run it at O0, so that the compiler doesn't optimise the calls away.
//@ revisions: DISC NO_DISC
//@ [DISC] needs-llvm-components: aarch64
//@ [DISC] compile-flags: --target=aarch64-unknown-linux-pauthtest --crate-type=lib -Zpointer-authentication=+function-pointer-type-discrimination -C opt-level=0
//@ [NO_DISC] needs-llvm-components: aarch64
//@ [NO_DISC] compile-flags: --target=aarch64-unknown-linux-pauthtest --crate-type=lib -Zpointer-authentication=-function-pointer-type-discrimination -C opt-level=0
//
// This was an old regression, where we still were using `scalar_to_backend` (no signing) and
// `scalar_to_backend_with_pac` (signing function pointesr) and `read_scalar` closure
// (compiler/rustc_codegen_ssa/src/mir/operand.rs) was incorrectly using the non-signing version.
// Now, `scalar_to_backend` uses session's default schema.

#![feature(no_core, lang_items)]
#![no_std]
#![no_core]
#![crate_type = "lib"]
extern crate minicore;

extern "C" {
    fn f(ctx: *mut i32) -> i32;
}

type FnPtr = unsafe extern "C" fn(*mut i32) -> i32;

#[used]
// Baseline.
// DISC: @{{.*}}T_PTR = constant ptr ptrauth (ptr @{{.*}}f, i32 0, i64 12410), align 8
// NO_DISC: @{{.*}}T_PTR = constant ptr ptrauth (ptr @{{.*}}f, i32 0), align 8
static T_PTR: FnPtr = f;

// ScalarPair, function pointer at field `a`.
#[repr(C)]
struct Pair {
    f: FnPtr,
    x: i32,
}
const PAIR: Pair = Pair { f, x: 2 };

// ScalarPair, function pointer at field `b`
#[repr(C)]
struct PairRev {
    x: i32,
    f: FnPtr,
}
const PAIR_REV: PairRev = PairRev { x: 2, f };

// DISC: private unnamed_addr constant <{ ptr, [8 x i8] }> <{ ptr ptrauth (ptr @{{.*}}f, i32 0, i64 12410), [8 x i8]
// NO_DISC: private unnamed_addr constant <{ ptr, [8 x i8] }> <{ ptr ptrauth (ptr @{{.*}}f, i32 0), [8 x i8]
#[repr(C)]
struct Trio {
    f: FnPtr,
    x: i32,
    y: i32,
}
const TRIO: Trio = Trio { f, x: 3, y: 4 };

// CHECK-LABEL: main
pub fn main() {
    let mut x = 42i32;
    unsafe {
        // DISC: call i32 ptrauth (ptr @f, i32 0, i64 12410)(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 12410) ]
        // NO_DISC: call i32 ptrauth (ptr @f, i32 0)(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 0) ]
        let _ = T_PTR(&mut x as *mut i32);

        // DISC: call i32 ptrauth (ptr @f, i32 0, i64 12410)(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 12410) ]
        // NO_DISC: call i32 ptrauth (ptr @f, i32 0)(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 0) ]
        let _ = (PAIR.f)(&mut x as *mut i32);

        // DISC: call i32 ptrauth (ptr @f, i32 0, i64 12410)(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 12410) ]
        // NO_DISC: call i32 ptrauth (ptr @f, i32 0)(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 0) ]
        let _ = (PAIR_REV.f)(&mut x as *mut i32);

        // DISC: call i32 %{{.*}}(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 12410) ]
        // NO_DISC: call i32 %{{.*}}(ptr %x) {{.*}} [ "ptrauth"(i32 0, i64 0) ]
        let _ = (TRIO.f)(&mut x as *mut i32);
    }
}
