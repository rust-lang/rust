//@ add-minicore
//@ revisions: loongarch32s loongarch32r loongarch64

//@ assembly-output: emit-asm

//@[loongarch32s] compile-flags: --target loongarch32-unknown-none -Ctarget-feature=+32s
//@[loongarch32s] needs-llvm-components: loongarch

//@[loongarch32r] compile-flags: --target loongarch32-unknown-none
//@[loongarch32r] needs-llvm-components: loongarch

//@[loongarch64] compile-flags: --target loongarch64-unknown-none
//@[loongarch64] needs-llvm-components: loongarch

//@ compile-flags: -Ctarget-feature=+lasx -Zmerge-functions=disabled

#![feature(asm_experimental_reg, no_core, f16)]
#![crate_type = "rlib"]
#![no_core]
#![allow(asm_sub_register, non_camel_case_types)]

extern crate minicore;
use minicore::simd::*;
use minicore::*;

type ptr = *const i32;

extern "C" {
    fn extern_func();
    static extern_static: u8;
}

// CHECK-LABEL: sym_fn:
// CHECK: #APP
// loongarch64: pcalau12i $t0, %got_pc_hi20(extern_func)
// loongarch64: ld.d $t0, $t0, %got_pc_lo12(extern_func)
// loongarch32s: pcalau12i $t0, %got_pc_hi20(extern_func)
// loongarch32s: ld.w $t0, $t0, %got_pc_lo12(extern_func)
// loongarch32r: pcaddu12i $t0, %got_pcadd_hi20(extern_func)
// loongarch32r: ld.w $t0, $t0, %got_pcadd_lo12(.Lpcadd_hi0)
// CHECK: #NO_APP
#[no_mangle]
pub unsafe fn sym_fn() {
    asm!("la.got $r12, {}", sym extern_func);
}

// CHECK-LABEL: sym_static:
// CHECK: #APP
// loongarch64: pcalau12i $t0, %got_pc_hi20(extern_static)
// loongarch64: ld.d $t0, $t0, %got_pc_lo12(extern_static)
// loongarch32s: pcalau12i $t0, %got_pc_hi20(extern_static)
// loongarch32s: ld.w $t0, $t0, %got_pc_lo12(extern_static)
// loongarch32r: pcaddu12i $t0, %got_pcadd_hi20(extern_static)
// loongarch32r: ld.w $t0, $t0, %got_pcadd_lo12(.Lpcadd_hi1)

// CHECK: #NO_APP
#[no_mangle]
pub unsafe fn sym_static() {
    asm!("la.got $r12, {}", sym extern_static);
}

macro_rules! check {
    ($func:ident, $ty:ty, $class:ident, $mov:literal) => {
        #[no_mangle]
        pub unsafe fn $func(x: $ty) -> $ty {
            let _uninit: MaybeUninit<$ty>;
            asm!(
                concat!($mov," {}, {}"),
                out($class) _uninit,
                in($class) MaybeUninit::<$ty>::uninit()
            );
            let y;
            asm!(concat!($mov," {}, {}"), out($class) y, in($class) x);
            y
        }
    };
}

macro_rules! check_reg {
    ($func:ident, $ty:ty, $reg:tt, $mov:literal) => {
        #[no_mangle]
        pub unsafe fn $func(x: $ty) -> $ty {
            let _uninit: MaybeUninit<$ty>;
            asm!(
                concat!($mov, " ", $reg, ", ", $reg),
                lateout($reg) _uninit,
                in($reg) MaybeUninit::<$ty>::uninit()
            );
            let y;
            asm!(concat!($mov, " ", $reg, ", ", $reg), lateout($reg) y, in($reg) x);
            y
        }
    };
}

// CHECK-LABEL: reg_i8:
// CHECK: #APP
// CHECK: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// CHECK: #NO_APP
check!(reg_i8, i8, reg, "move");

// CHECK-LABEL: reg_i16:
// CHECK: #APP
// CHECK: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// CHECK: #NO_APP
check!(reg_i16, i16, reg, "move");

// CHECK-LABEL: reg_f16:
// CHECK: #APP
// CHECK: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// CHECK: #NO_APP
check!(reg_f16, f16, reg, "move");

// CHECK-LABEL: reg_i32:
// CHECK: #APP
// CHECK: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// CHECK: #NO_APP
check!(reg_i32, i32, reg, "move");

// CHECK-LABEL: reg_f32:
// CHECK: #APP
// CHECK: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// CHECK: #NO_APP
check!(reg_f32, f32, reg, "move");

// loongarch64-LABEL: reg_i64:
// loongarch64: #APP
// loongarch64: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// loongarch64: #NO_APP
#[cfg(loongarch64)]
check!(reg_i64, i64, reg, "move");

// loongarch64-LABEL: reg_f64:
// loongarch64: #APP
// loongarch64: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// loongarch64: #NO_APP
#[cfg(loongarch64)]
check!(reg_f64, f64, reg, "move");

// CHECK-LABEL: reg_ptr:
// CHECK: #APP
// CHECK: move ${{[a-z0-9]+}}, ${{[a-z0-9]+}}
// CHECK: #NO_APP
check!(reg_ptr, ptr, reg, "move");

// CHECK-LABEL: freg_f16:
// CHECK: #APP
// CHECK: fmov.s $f{{[a-z0-9]+}}, $f{{[a-z0-9]+}}
// CHECK: #NO_APP
check!(freg_f16, f16, freg, "fmov.s");

// CHECK-LABEL: freg_f32:
// CHECK: #APP
// CHECK: fmov.s $f{{[a-z0-9]+}}, $f{{[a-z0-9]+}}
// CHECK: #NO_APP
check!(freg_f32, f32, freg, "fmov.s");

// CHECK-LABEL: freg_f64:
// CHECK: #APP
// CHECK: fmov.d $f{{[a-z0-9]+}}, $f{{[a-z0-9]+}}
// CHECK: #NO_APP
check!(freg_f64, f64, freg, "fmov.d");

// CHECK-LABEL: r4_i8:
// CHECK: #APP
// CHECK: move $a0, $a0
// CHECK: #NO_APP
check_reg!(r4_i8, i8, "$r4", "move");

// CHECK-LABEL: r4_i16:
// CHECK: #APP
// CHECK: move $a0, $a0
// CHECK: #NO_APP
check_reg!(r4_i16, i16, "$r4", "move");

// CHECK-LABEL: r4_f16:
// CHECK: #APP
// CHECK: move $a0, $a0
// CHECK: #NO_APP
check_reg!(r4_f16, f16, "$r4", "move");

// CHECK-LABEL: r4_i32:
// CHECK: #APP
// CHECK: move $a0, $a0
// CHECK: #NO_APP
check_reg!(r4_i32, i32, "$r4", "move");

// CHECK-LABEL: r4_f32:
// CHECK: #APP
// CHECK: move $a0, $a0
// CHECK: #NO_APP
check_reg!(r4_f32, f32, "$r4", "move");

// loongarch64-LABEL: r4_i64:
// loongarch64: #APP
// loongarch64: move $a0, $a0
// loongarch64: #NO_APP
#[cfg(loongarch64)]
check_reg!(r4_i64, i64, "$r4", "move");

// loongarch64-LABEL: r4_f64:
// loongarch64: #APP
// loongarch64: move $a0, $a0
// loongarch64: #NO_APP
#[cfg(loongarch64)]
check_reg!(r4_f64, f64, "$r4", "move");

// CHECK-LABEL: r4_ptr:
// CHECK: #APP
// CHECK: move $a0, $a0
// CHECK: #NO_APP
check_reg!(r4_ptr, ptr, "$r4", "move");

// CHECK-LABEL: f0_f16:
// CHECK: #APP
// CHECK: fmov.s $f{{[a-z0-9]+}}, $f{{[a-z0-9]+}}
// CHECK: #NO_APP
check_reg!(f0_f16, f16, "$f0", "fmov.s");

// CHECK-LABEL: f0_f32:
// CHECK: #APP
// CHECK: fmov.s $f{{[a-z0-9]+}}, $f{{[a-z0-9]+}}
// CHECK: #NO_APP
check_reg!(f0_f32, f32, "$f0", "fmov.s");

// CHECK-LABEL: f0_f64:
// CHECK: #APP
// CHECK: fmov.d $f{{[a-z0-9]+}}, $f{{[a-z0-9]+}}
// CHECK: #NO_APP
check_reg!(f0_f64, f64, "$f0", "fmov.d");

// CHECK-LABEL: vreg_i8x16:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_i8x16, i8x16, vreg, "vneg.b");

// CHECK-LABEL: vreg_i128:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_i128, i128, vreg, "vneg.b");

// CHECK-LABEL: vreg_f16:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_f16, f16, vreg, "vneg.b");

// CHECK-LABEL: vreg_f32:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_f32, f32, vreg, "vneg.b");

// CHECK-LABEL: vreg_f64:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_f64, f64, vreg, "vneg.b");

// CHECK-LABEL: vreg_i16x8:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_i16x8, i16x8, vreg, "vneg.b");

// CHECK-LABEL: vreg_i32x4:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_i32x4, i32x4, vreg, "vneg.b");

// CHECK-LABEL: vreg_i64x2:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_i64x2, i64x2, vreg, "vneg.b");

// CHECK-LABEL: vreg_f32x4:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_f32x4, f32x4, vreg, "vneg.b");

// CHECK-LABEL: vreg_f64x2:
// CHECK: #APP
// CHECK: vneg.b $vr{{[0-9]+}}, $vr{{[0-9]+}}
// CHECK: #NO_APP
check!(vreg_f64x2, f64x2, vreg, "vneg.b");

// CHECK-LABEL: vr0_i8x16:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_i8x16, i8x16, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_i128:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_i128, i128, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_f16:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_f16, f16, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_f32:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_f32, f32, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_f64:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_f64, f64, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_i16x8:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_i16x8, i16x8, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_i32x4:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_i32x4, i32x4, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_i64x2:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_i64x2, i64x2, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_f32x4:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_f32x4, f32x4, "$vr0", "vneg.b");

// CHECK-LABEL: vr0_f64x2:
// CHECK: #APP
// CHECK: vneg.b $vr0, $vr0
// CHECK: #NO_APP
check_reg!(vr0_f64x2, f64x2, "$vr0", "vneg.b");

// CHECK-LABEL: xreg_i8x32:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i8x32, i8x32, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i128:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i128, i128, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f16:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f16, f16, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f32:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f32, f32, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f64:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f64, f64, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i8x16:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i8x16, i8x16, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i16x8:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i16x8, i16x8, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i32x4:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i32x4, i32x4, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i64x2:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i64x2, i64x2, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f32x4:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f32x4, f32x4, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f64x2:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f64x2, f64x2, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i16x16:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i16x16, i16x16, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i32x8:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i32x8, i32x8, xreg, "xvneg.b");

// CHECK-LABEL: xreg_i64x4:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_i64x4, i64x4, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f32x8:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f32x8, f32x8, xreg, "xvneg.b");

// CHECK-LABEL: xreg_f64x4:
// CHECK: #APP
// CHECK: xvneg.b $xr{{[0-9]+}}, $xr{{[0-9]+}}
// CHECK: #NO_APP
check!(xreg_f64x4, f64x4, xreg, "xvneg.b");

// CHECK-LABEL: xr0_i8x32:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i8x32, i8x32, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i128:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i128, i128, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f16:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f16, f16, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f32:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f32, f32, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f64:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f64, f64, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i8x16:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i8x16, i8x16, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i16x8:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i16x8, i16x8, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i32x4:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i32x4, i32x4, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i64x2:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i64x2, i64x2, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f32x4:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f32x4, f32x4, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f64x2:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f64x2, f64x2, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i16x16:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i16x16, i16x16, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i32x8:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i32x8, i32x8, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_i64x4:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_i64x4, i64x4, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f32x8:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f32x8, f32x8, "$xr0", "xvneg.b");

// CHECK-LABEL: xr0_f64x4:
// CHECK: #APP
// CHECK: xvneg.b $xr0, $xr0
// CHECK: #NO_APP
check_reg!(xr0_f64x4, f64x4, "$xr0", "xvneg.b");
