//@ add-minicore
//@ assembly-output: emit-asm
//@ compile-flags: -Zmerge-functions=disabled
//@ compile-flags: --target m68k-unknown-linux-gnu
//@ needs-llvm-components: m68k

#![feature(no_core, asm_experimental_arch)]
#![crate_type = "rlib"]
#![no_core]
#![allow(non_camel_case_types)]

extern crate minicore;
use minicore::*;

type ptr = *const u64;

macro_rules! check {
    ($func:ident $ty:ident $class:ident $mov:literal) => {
        #[no_mangle]
        pub unsafe fn $func(x: $ty) -> $ty {
            let _uninit: MaybeUninit<$ty>;
            asm!(
                concat!($mov, " {}, {};"),
                out($class) _uninit,
                in($class) MaybeUninit::<$ty>::uninit()
            );
            let y;
            asm!(concat!($mov, " {}, {};"), out($class) y, in($class) x);
            y
        }
    };
    ($func:ident $ty:ident $reg:tt $mov:literal) => {
        #[no_mangle]
        pub unsafe fn $func(x: $ty) -> $ty {
            let _uninit: MaybeUninit<$ty>;
            asm!(
                concat!($mov, " %", $reg, ", %", $reg),
                lateout($reg) _uninit,
                in($reg) MaybeUninit::<$ty>::uninit()
            );
            let y;
            asm!(concat!($mov, " %", $reg, ", %", $reg), lateout($reg) y, in($reg) x);
            y
        }
    };
}

// CHECK-LABEL: reg_data_i8:
// CHECK: ;APP
// CHECK: move.b %d{{[0-9]}}, %d{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_data_i8 i8 reg_data "move.b");

// CHECK-LABEL: reg_data_i16:
// CHECK: ;APP
// CHECK: move.w %d{{[0-9]}}, %d{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_data_i16 i16 reg_data "move.w");

// CHECK-LABEL: reg_data_i32:
// CHECK: ;APP
// CHECK: move.l %d{{[0-9]}}, %d{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_data_i32 i32 reg_data "move.l");

// CHECK-LABEL: reg_data_ptr:
// CHECK: ;APP
// CHECK: move.l %d{{[0-9]}}, %d{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_data_ptr ptr reg_data "move.l");

// CHECK-LABEL: reg_addr_i16:
// CHECK: ;APP
// CHECK: move.w %a{{[0-9]}}, %a{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_addr_i16 i16 reg_addr "move.w");

// CHECK-LABEL: reg_addr_i32:
// CHECK: ;APP
// CHECK: move.l %a{{[0-9]}}, %a{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_addr_i32 i32 reg_addr "move.l");

// CHECK-LABEL: reg_addr_ptr:
// CHECK: ;APP
// CHECK: move.l %a{{[0-9]}}, %a{{[0-9]}}
// CHECK: ;NO_APP
check!(reg_addr_ptr ptr reg_addr "move.l");

// CHECK-LABEL: reg_i16:
// CHECK: ;APP
// CHECK: move.w %{{[da][0-9]}}, %{{[da][0-9]}}
// CHECK: ;NO_APP
check!(reg_i16 i16 reg "move.w");

// CHECK-LABEL: reg_i32:
// CHECK: ;APP
// CHECK: move.l %{{[da][0-9]}}, %{{[da][0-9]}}
// CHECK: ;NO_APP
check!(reg_i32 i32 reg "move.l");

// CHECK-LABEL: reg_ptr:
// CHECK: ;APP
// CHECK: move.l %{{[da][0-9]}}, %{{[da][0-9]}}
// CHECK: ;NO_APP
check!(reg_ptr ptr reg "move.l");

// CHECK-LABEL: d0_i8:
// CHECK: ;APP
// CHECK: move.b %d0, %d0
// CHECK: ;NO_APP
check!(d0_i8 i8 "d0" "move.b");

// CHECK-LABEL: d0_i16:
// CHECK: ;APP
// CHECK: move.w %d0, %d0
// CHECK: ;NO_APP
check!(d0_i16 i16 "d0" "move.w");

// CHECK-LABEL: d0_i32:
// CHECK: ;APP
// CHECK: move.l %d0, %d0
// CHECK: ;NO_APP
check!(d0_i32 i32 "d0" "move.l");

// CHECK-LABEL: d0_ptr:
// CHECK: ;APP
// CHECK: move.l %d0, %d0
// CHECK: ;NO_APP
check!(d0_ptr ptr "d0" "move.l");

// CHECK-LABEL: a0_i16:
// CHECK: ;APP
// CHECK: move.w %a0, %a0
// CHECK: ;NO_APP
check!(a0_i16 i16 "a0" "move.w");

// CHECK-LABEL: a0_i32:
// CHECK: ;APP
// CHECK: move.l %a0, %a0
// CHECK: ;NO_APP
check!(a0_i32 i32 "a0" "move.l");

// CHECK-LABEL: a0_ptr:
// CHECK: ;APP
// CHECK: move.l %a0, %a0
// CHECK: ;NO_APP
check!(a0_ptr ptr "a0" "move.l");
