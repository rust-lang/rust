//@ revisions: hvx64 hvx128
//@ add-minicore
//@ assembly-output: emit-asm
//@ compile-flags: --target hexagon-unknown-linux-musl
//@[hvx64] compile-flags: -C target-feature=-hvx-length128b,+hvx-length64b
//@[hvx128] compile-flags: -C target-feature=+hvx-length128b
//@ compile-flags: -Zmerge-functions=disabled
//@ needs-llvm-components: hexagon

#![feature(no_core, asm_experimental_arch)]
#![crate_type = "rlib"]
#![no_core]
#![allow(asm_sub_register, non_camel_case_types)]

extern crate minicore;
use minicore::simd::*;
use minicore::*;

type ptr = *const i32;

#[cfg(hvx64)]
type HvxVector = Simd<i32, 16>;
#[cfg(hvx128)]
type HvxVector = Simd<i32, 32>;
#[cfg(hvx64)]
type HvxPair = Simd<i32, 32>;
#[cfg(hvx128)]
type HvxPair = Simd<i32, 64>;

extern "C" {
    fn extern_func();
    static extern_static: u8;
}

macro_rules! check {
    ($func:ident $ty:ident $class:ident) => {
        #[no_mangle]
        pub unsafe fn $func(x: $ty) -> $ty {
            let _uninit: MaybeUninit<$ty>;
            asm!("{} = {}", out($class) _uninit, in($class) MaybeUninit::<$ty>::uninit());
            let y;
            asm!("{} = {}", out($class) y, in($class) x);
            y
        }
    };
}

macro_rules! check_reg {
    ($func:ident $ty:ident $reg:tt) => {
        #[no_mangle]
        pub unsafe fn $func(x: $ty) -> $ty {
            let _uninit: MaybeUninit<$ty>;
            asm!(
                concat!($reg, " = ", $reg),
                lateout($reg) _uninit,
                in($reg) MaybeUninit::<$ty>::uninit()
            );
            let y;
            asm!(concat!($reg, " = ", $reg), lateout($reg) y, in($reg) x);
            y
        }
    };
}

// CHECK-LABEL: sym_static:
// CHECK: InlineAsm Start
// CHECK: r0 = {{#+}}extern_static
// CHECK: InlineAsm End
#[no_mangle]
pub unsafe fn sym_static() {
    asm!("r0 = #{}", sym extern_static);
}

// CHECK-LABEL: sym_fn:
// CHECK: InlineAsm Start
// CHECK: r0 = {{#+}}extern_func
// CHECK: InlineAsm End
#[no_mangle]
pub unsafe fn sym_fn() {
    asm!("r0 = #{}", sym extern_func);
}

// This is a test for multi-instruction packets,
// which require the escaped braces.
//
// CHECK-LABEL: packet:
// CHECK: InlineAsm Start
// CHECK: {
// CHECK:   r{{[0-9]+}} = r0
// CHECK:   memw(r1{{(\+#0)?}}) = r{{[0-9]+}}
// CHECK: }
// CHECK: InlineAsm End
#[no_mangle]
pub unsafe fn packet() {
    let val = 1024;
    asm!("{{
        {} = r0
        memw(r1) = {}
    }}", out(reg) _, in(reg) &val);
}

// CHECK-LABEL: reg_ptr:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}} = r{{[0-9]+}}
// CHECK: InlineAsm End
check!(reg_ptr ptr reg);

// CHECK-LABEL: reg_f32:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}} = r{{[0-9]+}}
// CHECK: InlineAsm End
check!(reg_f32 f32 reg);

// CHECK-LABEL: reg_i32:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}} = r{{[0-9]+}}
// CHECK: InlineAsm End
check!(reg_i32 i32 reg);

// CHECK-LABEL: reg_i8:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}} = r{{[0-9]+}}
// CHECK: InlineAsm End
check!(reg_i8 i8 reg);

// CHECK-LABEL: reg_i16:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}} = r{{[0-9]+}}
// CHECK: InlineAsm End
check!(reg_i16 i16 reg);

// CHECK-LABEL: r0_ptr:
// CHECK: InlineAsm Start
// CHECK: r0 = r0
// CHECK: InlineAsm End
check_reg!(r0_ptr ptr "r0");

// CHECK-LABEL: r0_f32:
// CHECK: InlineAsm Start
// CHECK: r0 = r0
// CHECK: InlineAsm End
check_reg!(r0_f32 f32 "r0");

// CHECK-LABEL: r0_i32:
// CHECK: InlineAsm Start
// CHECK: r0 = r0
// CHECK: InlineAsm End
check_reg!(r0_i32 i32 "r0");

// CHECK-LABEL: r0_i8:
// CHECK: InlineAsm Start
// CHECK: r0 = r0
// CHECK: InlineAsm End
check_reg!(r0_i8 i8 "r0");

// CHECK-LABEL: r0_i16:
// CHECK: InlineAsm Start
// CHECK: r0 = r0
// CHECK: InlineAsm End
check_reg!(r0_i16 i16 "r0");

// ===== Register pair (reg_pair) tests =====

// CHECK-LABEL: reg_pair_i64:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}}:{{[0-9]+}} = combine(r{{[0-9]+}},r{{[0-9]+}})
// CHECK: InlineAsm End
check!(reg_pair_i64 i64 reg_pair);

// CHECK-LABEL: reg_pair_f64:
// CHECK: InlineAsm Start
// CHECK: r{{[0-9]+}}:{{[0-9]+}} = combine(r{{[0-9]+}},r{{[0-9]+}})
// CHECK: InlineAsm End
check!(reg_pair_f64 f64 reg_pair);

// CHECK-LABEL: r1_0_i64:
// CHECK: InlineAsm Start
// CHECK: r1:0 = combine(r1,r0)
// CHECK: InlineAsm End
check_reg!(r1_0_i64 i64 "r1:0");

// CHECK-LABEL: r1_0_f64:
// CHECK: InlineAsm Start
// CHECK: r1:0 = combine(r1,r0)
// CHECK: InlineAsm End
check_reg!(r1_0_f64 f64 "r1:0");

// ===== HVX vector register (vreg) tests =====

// CHECK-LABEL: vreg_vector:
// CHECK: InlineAsm Start
// CHECK: v{{[0-9]+}} = v{{[0-9]+}}
// CHECK: InlineAsm End
check!(vreg_vector HvxVector vreg);

// CHECK-LABEL: v0_vector:
// CHECK: InlineAsm Start
// CHECK: v0 = v0
// CHECK: InlineAsm End
check_reg!(v0_vector HvxVector "v0");

// ===== HVX vector pair (vreg_pair) tests =====

// CHECK-LABEL: vreg_pair_vector:
// CHECK: InlineAsm Start
// CHECK: v{{[0-9]+}}:{{[0-9]+}} = vcombine(r{{[0-9]+}},r{{[0-9]+}})
// CHECK: InlineAsm End
check!(vreg_pair_vector HvxPair vreg_pair);

// CHECK-LABEL: v1_0_vector:
// CHECK: InlineAsm Start
// CHECK: v1:0 = vcombine(r1,r0)
// CHECK: InlineAsm End
check_reg!(v1_0_vector HvxPair "v1:0");
