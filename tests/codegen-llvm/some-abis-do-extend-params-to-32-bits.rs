//@ add-minicore
//@ compile-flags: -Cno-prepopulate-passes -Copt-level=0

//@ revisions:x86_64-linux x86_64-darwin x86_64-uefi i686-linux i686-darwin i686-windows aarch64-apple aarch64-windows aarch64-linux arm riscv hexagon

//@[x86_64-uefi] compile-flags: --target x86_64-unknown-uefi
//@[x86_64-uefi] needs-llvm-components: x86
//@[x86_64-linux] compile-flags: --target x86_64-unknown-linux-gnu
//@[x86_64-linux] needs-llvm-components: x86
//@[x86_64-darwin] compile-flags: --target x86_64-apple-darwin
//@[x86_64-darwin] needs-llvm-components: x86
//@[i686-linux] compile-flags: --target i686-unknown-linux-musl
//@[i686-linux] needs-llvm-components: x86
//@[i686-darwin] compile-flags: --target i686-apple-darwin
//@[i686-darwin] needs-llvm-components: x86
//@[i686-windows] compile-flags: --target i686-pc-windows-msvc
//@[i686-windows] needs-llvm-components: x86
//@[aarch64-windows] compile-flags: --target aarch64-pc-windows-msvc
//@[aarch64-windows] needs-llvm-components: aarch64
//@[aarch64-linux] compile-flags: --target aarch64-unknown-linux-gnu
//@[aarch64-linux] needs-llvm-components: aarch64
//@[aarch64-apple] compile-flags: --target aarch64-apple-darwin
//@[aarch64-apple] needs-llvm-components: aarch64
//@[arm] compile-flags: --target armv7r-none-eabi
//@[arm] needs-llvm-components: arm
//@[riscv] compile-flags: --target riscv64gc-unknown-none-elf
//@[riscv] needs-llvm-components: riscv
//@[hexagon] compile-flags: --target hexagon-unknown-linux-musl
//@[hexagon] needs-llvm-components: hexagon

// See bottom of file for a corresponding C source file that is meant to yield
// equivalent declarations.
#![feature(no_core, lang_items)]
#![crate_type = "lib"]
#![no_std]
#![no_core]

extern crate minicore;
use minicore::*;

// The patterns in this file are written in the style of a table to make the
// uniformities and distinctions more apparent.
//
// NB: to check for **absence** of a return attribute, use a pattern
// `define {{(dso_local )?}}i1 @c_ret_bool()` and not just
// `i1 @c_ret_bool()`. Checking for `zeroext` in the substring
// `i1 @c_ret_bool()` will match `zeroext i1 @c_ret_bool()`, which is the
// opposite of your intention.
//
//                  ZERO/SIGN-EXTENDING TO 32 BITS            NON-EXTENDING
//                  ==============================  =======================
// x86_64-linux:                                    void @c_arg_bool(i1 %_a)
// x86_64-darwin:   void @c_arg_bool(i1 zeroext %_a)
// x86_64-uefi:     void @c_arg_bool(i1 zeroext %_a)
// i686-linux:                                      void @c_arg_bool(i1 %_a)
// i686-darwin:     void @c_arg_bool(i1 zeroext %_a)
// i686-windows:                                    void @c_arg_bool(i1 %_a)
// aarch64-apple:   void @c_arg_bool(i1 zeroext %_a)
// aarch64-windows:                                 void @c_arg_bool(i1 %_a)
// aarch64-linux:                                   void @c_arg_bool(i1 %_a)
// arm:             void @c_arg_bool(i1 zeroext %_a)
// riscv:           void @c_arg_bool(i1 zeroext %_a)
// hexagon:         void @c_arg_bool(i1 zeroext %_a)
#[no_mangle]
pub extern "C" fn c_arg_bool(_a: bool) {}

// x86_64-linux:                                    void @c_arg_u8(i8 %_a)
// x86_64-darwin:   void @c_arg_u8(i8 zeroext %_a)
// x86_64-uefi:     void @c_arg_u8(i8 zeroext %_a)
// i686-linux:                                      void @c_arg_u8(i8 %_a)
// i686-darwin:     void @c_arg_u8(i8 zeroext %_a)
// i686-windows:                                    void @c_arg_u8(i8 %_a)
// aarch64-apple:   void @c_arg_u8(i8 zeroext %_a)
// aarch64-windows:                                 void @c_arg_u8(i8 %_a)
// aarch64-linux:                                   void @c_arg_u8(i8 %_a)
// arm:             void @c_arg_u8(i8 zeroext %_a)
// riscv:           void @c_arg_u8(i8 zeroext %_a)
// hexagon:         void @c_arg_u8(i8 zeroext %_a)
#[no_mangle]
pub extern "C" fn c_arg_u8(_a: u8) {}

// x86_64-linux:                                    void @c_arg_u16(i16 %_a)
// x86_64-darwin:   void @c_arg_u16(i16 zeroext %_a)
// x86_64-uefi:     void @c_arg_u16(i16 zeroext %_a)
// i686-linux:                                      void @c_arg_u16(i16 %_a)
// i686-darwin:     void @c_arg_u16(i16 zeroext %_a)
// i686-windows:                                    void @c_arg_u16(i16 %_a)
// aarch64-apple:   void @c_arg_u16(i16 zeroext %_a)
// aarch64-windows:                                 void @c_arg_u16(i16 %_a)
// aarch64-linux:                                   void @c_arg_u16(i16 %_a)
// arm:             void @c_arg_u16(i16 zeroext %_a)
// riscv:           void @c_arg_u16(i16 zeroext %_a)
// hexagon:         void @c_arg_u16(i16 zeroext %_a)
#[no_mangle]
pub extern "C" fn c_arg_u16(_a: u16) {}

// x86_64-linux:                                    void @c_arg_u32(i32 %_a)
// x86_64-darwin:                                   void @c_arg_u32(i32 %_a)
// x86_64-uefi:                                     void @c_arg_u32(i32 %_a)
// i686-linux:                                      void @c_arg_u32(i32 %_a)
// i686-darwin:                                     void @c_arg_u32(i32 %_a)
// i686-windows:                                    void @c_arg_u32(i32 %_a)
// aarch64-apple:                                   void @c_arg_u32(i32 %_a)
// aarch64-windows:                                 void @c_arg_u32(i32 %_a)
// aarch64-linux:                                   void @c_arg_u32(i32 %_a)
// arm:                                             void @c_arg_u32(i32 %_a)
// riscv:           void @c_arg_u32(i32 signext %_a)
// hexagon:         void @c_arg_u32(i32 %_a)
#[no_mangle]
pub extern "C" fn c_arg_u32(_a: u32) {}

// x86_64-linux:                                    void @c_arg_u64(i64 %_a)
// x86_64-darwin:                                   void @c_arg_u64(i64 %_a)
// x86_64-uefi:                                     void @c_arg_u64(i64 %_a)
// i686-linux:                                      void @c_arg_u64(i64 %_a)
// i686-darwin:                                     void @c_arg_u64(i64 %_a)
// i686-windows:                                    void @c_arg_u64(i64 %_a)
// aarch64-apple:                                   void @c_arg_u64(i64 %_a)
// aarch64-windows:                                 void @c_arg_u64(i64 %_a)
// aarch64-linux:                                   void @c_arg_u64(i64 %_a)
// arm:                                             void @c_arg_u64(i64 %_a)
// riscv:                                           void @c_arg_u64(i64 %_a)
// hexagon:                                         void @c_arg_u64(i64 %_a)
#[no_mangle]
pub extern "C" fn c_arg_u64(_a: u64) {}

// x86_64-linux:                                    void @c_arg_i8(i8 %_a)
// x86_64-darwin:   void @c_arg_i8(i8 signext %_a)
// x86_64-uefi:     void @c_arg_i8(i8 signext %_a)
// i686-linux:                                      void @c_arg_i8(i8 %_a)
// i686-darwin:     void @c_arg_i8(i8 signext %_a)
// i686-windows:                                    void @c_arg_i8(i8 %_a)
// aarch64-apple:   void @c_arg_i8(i8 signext %_a)
// aarch64-windows:                                 void @c_arg_i8(i8 %_a)
// aarch64-linux:                                   void @c_arg_i8(i8 %_a)
// arm:             void @c_arg_i8(i8 signext %_a)
// riscv:           void @c_arg_i8(i8 signext %_a)
// hexagon:         void @c_arg_i8(i8 signext %_a)
#[no_mangle]
pub extern "C" fn c_arg_i8(_a: i8) {}

// x86_64-linux:                                    void @c_arg_i16(i16 %_a)
// x86_64-darwin:   void @c_arg_i16(i16 signext %_a)
// x86_64-uefi:     void @c_arg_i16(i16 signext %_a)
// i686-linux:                                      void @c_arg_i16(i16 %_a)
// i686-darwin:     void @c_arg_i16(i16 signext %_a)
// i686-windows:                                    void @c_arg_i16(i16 %_a)
// aarch64-apple:   void @c_arg_i16(i16 signext %_a)
// aarch64-windows:                                 void @c_arg_i16(i16 %_a)
// aarch64-linux:                                   void @c_arg_i16(i16 %_a)
// arm:             void @c_arg_i16(i16 signext %_a)
// riscv:           void @c_arg_i16(i16 signext %_a)
// hexagon:         void @c_arg_i16(i16 signext %_a)
#[no_mangle]
pub extern "C" fn c_arg_i16(_a: i16) {}

// x86_64-linux:                                    void @c_arg_i32(i32 %_a)
// x86_64-darwin:                                   void @c_arg_i32(i32 %_a)
// x86_64-uefi:                                     void @c_arg_i32(i32 %_a)
// i686-linux:                                      void @c_arg_i32(i32 %_a)
// i686-darwin:                                     void @c_arg_i32(i32 %_a)
// i686-windows:                                    void @c_arg_i32(i32 %_a)
// aarch64-apple:                                   void @c_arg_i32(i32 %_a)
// aarch64-windows:                                 void @c_arg_i32(i32 %_a)
// aarch64-linux:                                   void @c_arg_i32(i32 %_a)
// arm:                                             void @c_arg_i32(i32 %_a)
// riscv:           void @c_arg_i32(i32 signext %_a)
// hexagon:         void @c_arg_i32(i32 %_a)
#[no_mangle]
pub extern "C" fn c_arg_i32(_a: i32) {}

// x86_64-linux:                                    void @c_arg_i64(i64 %_a)
// x86_64-darwin:                                   void @c_arg_i64(i64 %_a)
// x86_64-uefi:                                     void @c_arg_i64(i64 %_a)
// i686-linux:                                      void @c_arg_i64(i64 %_a)
// i686-darwin:                                     void @c_arg_i64(i64 %_a)
// i686-windows:                                    void @c_arg_i64(i64 %_a)
// aarch64-apple:                                   void @c_arg_i64(i64 %_a)
// aarch64-windows:                                 void @c_arg_i64(i64 %_a)
// aarch64-linux:                                   void @c_arg_i64(i64 %_a)
// arm:                                             void @c_arg_i64(i64 %_a)
// riscv:                                           void @c_arg_i64(i64 %_a)
// hexagon:                                         void @c_arg_i64(i64 %_a)
#[no_mangle]
pub extern "C" fn c_arg_i64(_a: i64) {}

// x86_64-linux:    zeroext i1 @c_ret_bool()
// x86_64-darwin:   zeroext i1 @c_ret_bool()
// x86_64-uefi:     zeroext i1 @c_ret_bool()
// i686-linux:      zeroext i1 @c_ret_bool()
// i686-darwin:     zeroext i1 @c_ret_bool()
// i686-windows:    zeroext i1 @c_ret_bool()
// aarch64-apple:   zeroext i1 @c_ret_bool()
// aarch64-windows:                                 define {{(dso_local )?}}i1 @c_ret_bool()
// aarch64-linux:                                   define {{(dso_local )?}}i1 @c_ret_bool()
// arm:             zeroext i1 @c_ret_bool()
// riscv:           zeroext i1 @c_ret_bool()
// hexagon:         zeroext i1 @c_ret_bool()
#[no_mangle]
pub extern "C" fn c_ret_bool() -> bool {
    false
}

// x86_64-linux:                                    define {{(dso_local )?}}i8 @c_ret_u8()
// x86_64-darwin:   zeroext i8 @c_ret_u8()
// x86_64-uefi:     zeroext i8 @c_ret_u8()
// i686-linux:      zeroext i8 @c_ret_u8()
// i686-darwin:     zeroext i8 @c_ret_u8()
// i686-windows:    zeroext i8 @c_ret_u8()
// aarch64-apple:   zeroext i8 @c_ret_u8()
// aarch64-windows:                                 define {{(dso_local )?}}i8 @c_ret_u8()
// aarch64-linux:                                   define {{(dso_local )?}}i8 @c_ret_u8()
// arm:             zeroext i8 @c_ret_u8()
// riscv:           zeroext i8 @c_ret_u8()
// hexagon:         zeroext i8 @c_ret_u8()
#[no_mangle]
pub extern "C" fn c_ret_u8() -> u8 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i16 @c_ret_u16()
// x86_64-darwin:   zeroext i16 @c_ret_u16()
// x86_64-uefi:     zeroext i16 @c_ret_u16()
// i686-linux:      zeroext i16 @c_ret_u16()
// i686-darwin:     zeroext i16 @c_ret_u16()
// i686-windows:    zeroext i16 @c_ret_u16()
// aarch64-apple:   zeroext i16 @c_ret_u16()
// aarch64-windows:                                 define {{(dso_local )?}}i16 @c_ret_u16()
// aarch64-linux:                                   define {{(dso_local )?}}i16 @c_ret_u16()
// arm:             zeroext i16 @c_ret_u16()
// riscv:           zeroext i16 @c_ret_u16()
// hexagon:         zeroext i16 @c_ret_u16()
#[no_mangle]
pub extern "C" fn c_ret_u16() -> u16 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i32 @c_ret_u32()
// x86_64-darwin:                                   define {{(dso_local )?}}i32 @c_ret_u32()
// x86_64-uefi:                                     define {{(dso_local )?}}i32 @c_ret_u32()
// i686-linux:                                      define {{(dso_local )?}}i32 @c_ret_u32()
// i686-darwin:                                     define {{(dso_local )?}}i32 @c_ret_u32()
// i686-windows:                                    define {{(dso_local )?}}i32 @c_ret_u32()
// aarch64-apple:                                   define {{(dso_local )?}}i32 @c_ret_u32()
// aarch64-windows:                                 define {{(dso_local )?}}i32 @c_ret_u32()
// aarch64-linux:                                   define {{(dso_local )?}}i32 @c_ret_u32()
// arm:                                             define {{(dso_local )?}}i32 @c_ret_u32()
// riscv:           signext i32 @c_ret_u32()
// hexagon:         define {{(dso_local )?}}i32 @c_ret_u32()
#[no_mangle]
pub extern "C" fn c_ret_u32() -> u32 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i64 @c_ret_u64()
// x86_64-darwin:                                   define {{(dso_local )?}}i64 @c_ret_u64()
// x86_64-uefi:                                     define {{(dso_local )?}}i64 @c_ret_u64()
// i686-linux:                                      define {{(dso_local )?}}i64 @c_ret_u64()
// i686-darwin:                                     define {{(dso_local )?}}i64 @c_ret_u64()
// i686-windows:                                    define {{(dso_local )?}}i64 @c_ret_u64()
// aarch64-apple:                                   define {{(dso_local )?}}i64 @c_ret_u64()
// aarch64-windows:                                 define {{(dso_local )?}}i64 @c_ret_u64()
// aarch64-linux:                                   define {{(dso_local )?}}i64 @c_ret_u64()
// arm:                                             define {{(dso_local )?}}i64 @c_ret_u64()
// riscv:                                           define {{(dso_local )?}}i64 @c_ret_u64()
// hexagon:                                         define {{(dso_local )?}}i64 @c_ret_u64()
#[no_mangle]
pub extern "C" fn c_ret_u64() -> u64 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i8 @c_ret_i8()
// x86_64-darwin:   signext i8 @c_ret_i8()
// x86_64-uefi:     signext i8 @c_ret_i8()
// i686-linux:      signext i8 @c_ret_i8()
// i686-darwin:     signext i8 @c_ret_i8()
// i686-windows:    signext i8 @c_ret_i8()
// aarch64-apple:   signext i8 @c_ret_i8()
// aarch64-windows:                                 define {{(dso_local )?}}i8 @c_ret_i8()
// aarch64-linux:                                   define {{(dso_local )?}}i8 @c_ret_i8()
// arm:             signext i8 @c_ret_i8()
// riscv:           signext i8 @c_ret_i8()
// hexagon:         signext i8 @c_ret_i8()
#[no_mangle]
pub extern "C" fn c_ret_i8() -> i8 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i16 @c_ret_i16()
// x86_64-darwin:   signext i16 @c_ret_i16()
// x86_64-uefi:     signext i16 @c_ret_i16()
// i686-linux:      signext i16 @c_ret_i16()
// i686-darwin:     signext i16 @c_ret_i16()
// i686-windows:    signext i16 @c_ret_i16()
// aarch64-apple:   signext i16 @c_ret_i16()
// aarch64-windows:                                 define {{(dso_local )?}}i16 @c_ret_i16()
// aarch64-linux:                                   define {{(dso_local )?}}i16 @c_ret_i16()
// arm:             signext i16 @c_ret_i16()
// riscv:           signext i16 @c_ret_i16()
// hexagon:         signext i16 @c_ret_i16()
#[no_mangle]
pub extern "C" fn c_ret_i16() -> i16 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i32 @c_ret_i32()
// x86_64-darwin:                                   define {{(dso_local )?}}i32 @c_ret_i32()
// x86_64-uefi:                                     define {{(dso_local )?}}i32 @c_ret_i32()
// i686-linux:                                      define {{(dso_local )?}}i32 @c_ret_i32()
// i686-darwin:                                     define {{(dso_local )?}}i32 @c_ret_i32()
// i686-windows:                                    define {{(dso_local )?}}i32 @c_ret_i32()
// aarch64-apple:                                   define {{(dso_local )?}}i32 @c_ret_i32()
// aarch64-windows:                                 define {{(dso_local )?}}i32 @c_ret_i32()
// aarch64-linux:                                   define {{(dso_local )?}}i32 @c_ret_i32()
// arm:                                             define {{(dso_local )?}}i32 @c_ret_i32()
// riscv:           signext i32 @c_ret_i32()
// hexagon:         define {{(dso_local )?}}i32 @c_ret_i32()
#[no_mangle]
pub extern "C" fn c_ret_i32() -> i32 {
    0
}

// x86_64-linux:                                    define {{(dso_local )?}}i64 @c_ret_i64()
// x86_64-darwin:                                   define {{(dso_local )?}}i64 @c_ret_i64()
// x86_64-uefi:                                     define {{(dso_local )?}}i64 @c_ret_i64()
// i686-linux:                                      define {{(dso_local )?}}i64 @c_ret_i64()
// i686-darwin:                                     define {{(dso_local )?}}i64 @c_ret_i64()
// i686-windows:                                    define {{(dso_local )?}}i64 @c_ret_i64()
// aarch64-apple:                                   define {{(dso_local )?}}i64 @c_ret_i64()
// aarch64-windows:                                 define {{(dso_local )?}}i64 @c_ret_i64()
// aarch64-linux:                                   define {{(dso_local )?}}i64 @c_ret_i64()
// arm:                                             define {{(dso_local )?}}i64 @c_ret_i64()
// riscv:                                           define {{(dso_local )?}}i64 @c_ret_i64()
// hexagon:                                         define {{(dso_local )?}}i64 @c_ret_i64()
#[no_mangle]
pub extern "C" fn c_ret_i64() -> i64 {
    0
}

// Some targets extend at the call-site, but don't assume extension at the callee. Test them here.
// x86_64-linux: call void @c_arg_bool(i1 zeroext %a)
// x86_64-linux: call void @c_arg_u8(i8 zeroext %b)
// x86_64-linux: call void @c_arg_u16(i16 zeroext %c)
// x86_64-linux: call void @c_arg_u32(i32 %d)
// x86_64-linux: call void @c_arg_i8(i8 signext %e)
// x86_64-linux: call void @c_arg_i16(i16 signext %f)
// x86_64-linux: call void @c_arg_i32(i32 %g)
// i686-linux: call void @c_arg_bool(i1 zeroext %a)
// i686-linux: call void @c_arg_u8(i8 zeroext %b)
// i686-linux: call void @c_arg_u16(i16 zeroext %c)
// i686-linux: call void @c_arg_u32(i32 %d)
// i686-linux: call void @c_arg_i8(i8 signext %e)
// i686-linux: call void @c_arg_i16(i16 signext %f)
// i686-linux: call void @c_arg_i32(i32 %g)
// i686-windows: call void @c_arg_bool(i1 zeroext %a)
// i686-windows: call void @c_arg_u8(i8 zeroext %b)
// i686-windows: call void @c_arg_u16(i16 zeroext %c)
// i686-windows: call void @c_arg_u32(i32 %d)
// i686-windows: call void @c_arg_i8(i8 signext %e)
// i686-windows: call void @c_arg_i16(i16 signext %f)
// i686-windows: call void @c_arg_i32(i32 %g)
pub fn call_site(a: bool, b: u8, c: u16, d: u32, e: i8, f: i16, g: i32) {
    c_arg_bool(a);
    c_arg_u8(b);
    c_arg_u16(c);
    c_arg_u32(d);
    c_arg_i8(e);
    c_arg_i16(f);
    c_arg_i32(g);
}

const C_SOURCE_FILE: &'static str = r##"
#include <stdbool.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>

void c_arg_bool(bool _a) { }

void c_arg_u8(uint8_t _a) { }
void c_arg_u16(uint16_t _a) { }
void c_arg_u32(uint32_t _a) { }
void c_arg_u64(uint64_t _a) { }

void c_arg_i8(int8_t _a) { }
void c_arg_i16(int16_t _a) { }
void c_arg_i32(int32_t _a) { }
void c_arg_i64(int64_t _a) { }

bool     c_ret_bool()  { return false; }

uint8_t  c_ret_u8()  { return 0; }
uint16_t c_ret_u16() { return 0; }
uint32_t c_ret_u32() { return 0; }
uint64_t c_ret_u64() { return 0; }

int8_t   c_ret_i8()  { return 0; }
int16_t  c_ret_i16() { return 0; }
int32_t  c_ret_i32() { return 0; }
int64_t  c_ret_i64() { return 0; }
"##;
