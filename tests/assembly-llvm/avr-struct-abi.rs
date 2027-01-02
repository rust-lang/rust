//@ add-minicore
//@ assembly-output: emit-asm
//@ compile-flags: -Copt-level=3 --target=avr-none -Zmerge-functions=disabled -Ctarget-cpu=atmega328p
//@ needs-llvm-components: avr

// Test that the right ABI is used for structs on AVR.

#![feature(no_core)]
#![crate_type = "lib"]
#![no_core]

extern crate minicore;
use minicore::num::Complex;
use minicore::*;

#[repr(C)]
pub struct Pair<T, U> {
    pub a: T,
    pub b: U,
}

// CHECK-LABEL: get_a
#[unsafe(no_mangle)]
extern "C" fn get_a(x: Pair<i16, i16>) -> i16 {
    // CHECK:      movw    r24, r22
    // CHECK-NEXT: ret
    x.a
}

// CHECK-LABEL: get_b
#[unsafe(no_mangle)]
extern "C" fn get_b(x: Pair<i16, i16>) -> i16 {
    // CHECK-NOT: mov
    // CHECK: ret
    x.b
}

// CHECK-LABEL: get_re
#[unsafe(no_mangle)]
extern "C" fn get_re(x: Complex<i16>) -> i16 {
    // CHECK:      movw    r24, r22
    // CHECK-NEXT: ret
    x.re
}

// CHECK-LABEL: get_im
#[unsafe(no_mangle)]
extern "C" fn get_im(x: Complex<i16>) -> i16 {
    // CHECK-NOT: mov
    // CHECK: ret
    x.im
}

#[repr(C)]
struct Array<T, const N: usize>([T; N]);

// CHECK-LABEL: odd_size
#[unsafe(no_mangle)]
extern "C" fn odd_size(_: Array<i8, 3>, y: i16) -> i16 {
    // CHECK:      movw    r24, r20
    // CHECK-NEXT: ret
    y
}

// CHECK-LABEL: exhaust_registers
#[unsafe(no_mangle)]
extern "C" fn exhaust_registers(_: Array<u8, 18>, y: u8) -> u8 {
    // CHECK:      push    r28
    // CHECK-NEXT: push    r29
    // CHECK-NEXT: in  r28, 61
    // CHECK-NEXT: in  r29, 62
    // CHECK-NEXT: ldd r24, Y+5
    // CHECK-NEXT: pop r29
    // CHECK-NEXT: pop r28
    // CHECK-NEXT: ret
    y
}

// CHECK-LABEL: does_not_fit_in_registers
#[unsafe(no_mangle)]
extern "C" fn does_not_fit_in_registers(_: Array<u8, 20>, y: u8) -> u8 {
    // CHECK:      push    r28
    // CHECK-NEXT: push    r29
    // CHECK-NEXT: in  r28, 61
    // CHECK-NEXT: in  r29, 62
    // CHECK-NEXT: ldd r24, Y+25
    // CHECK-NEXT: pop r29
    // CHECK-NEXT: pop r28
    // CHECK-NEXT: ret
    y
}

// CHECK-LABEL: variadic
#[unsafe(no_mangle)]
extern "C" fn variadic(f: extern "C" fn(_: i16, ...), a: i16, b: Array<u8, 3>, c: i32) {
    // CHECK:      in  r30, 61
    // CHECK-NEXT: in  r31, 62
    // CHECK-NEXT: subi    r30, 9
    // CHECK-NEXT: sbci    r31, 0
    // CHECK-NEXT: in  r0, 63
    // CHECK-NEXT: cli
    // CHECK-NEXT: out 62, r31
    // CHECK-NEXT: out 63, r0
    // CHECK-NEXT: out 61, r30
    // CHECK-NEXT: std Z+9, r17
    // CHECK-NEXT: std Z+8, r16
    // CHECK-NEXT: std Z+7, r15
    // CHECK-NEXT: std Z+6, r14
    // CHECK-NEXT: std Z+5, r20
    // CHECK-NEXT: std Z+4, r19
    // CHECK-NEXT: std Z+3, r18
    // CHECK-NEXT: std Z+2, r23
    // CHECK-NEXT: std Z+1, r22
    // CHECK-NEXT: movw    r30, r24
    // CHECK-NEXT: icall
    // CHECK-NEXT: in  r30, 61
    // CHECK-NEXT: in  r31, 62
    // CHECK-NEXT: adiw    r30, 9
    // CHECK-NEXT: in  r0, 63
    // CHECK-NEXT: cli
    // CHECK-NEXT: out 62, r31
    // CHECK-NEXT: out 63, r0
    // CHECK-NEXT: out 61, r30
    // CHECK-NEXT: ret
    f(a, b, c)
}

// CHECK-LABEL: return_3
#[unsafe(no_mangle)]
extern "C" fn return_3() -> Array<u8, 3> {
    // CHECK:      ldi r22, 1
    // CHECK-NEXT: ldi r23, 2
    // CHECK-NEXT: ldi r24, 3
    // CHECK-NEXT: ret
    Array([1, 2, 3])
}

// CHECK-LABEL: return_5
#[unsafe(no_mangle)]
extern "C" fn return_5() -> Array<u8, 5> {
    // CHECK:      ldi r18, 1
    // CHECK-NEXT: ldi r19, 2
    // CHECK-NEXT: ldi r20, 3
    // CHECK-NEXT: ldi r21, 4
    // CHECK-NEXT: ldi r22, 5
    // CHECK-NEXT: ret
    Array([1, 2, 3, 4, 5])
}

// CHECK-LABEL: return_8
#[unsafe(no_mangle)]
extern "C" fn return_8() -> Array<u8, 8> {
    // CHECK:      ldi r18, 1
    // CHECK-NEXT: ldi r19, 2
    // CHECK-NEXT: ldi r20, 3
    // CHECK-NEXT: ldi r21, 4
    // CHECK-NEXT: ldi r22, 5
    // CHECK-NEXT: ldi r23, 6
    // CHECK-NEXT: ldi r24, 7
    // CHECK-NEXT: ldi r25, 8
    // CHECK-NEXT: ret
    Array([1, 2, 3, 4, 5, 6, 7, 8])
}

// CHECK-LABEL: return_9
#[unsafe(no_mangle)]
extern "C" fn return_9() -> Array<u8, 9> {
    // CHECK:      ldi r18, 9
    // CHECK-NEXT: movw    r30, r24
    // CHECK-NEXT: std Z+8, r18
    // CHECK-NEXT: ldi r24, 7
    // CHECK-NEXT: ldi r25, 8
    // CHECK-NEXT: std Z+7, r25
    // CHECK-NEXT: std Z+6, r24
    // CHECK-NEXT: ldi r24, 5
    // CHECK-NEXT: ldi r25, 6
    // CHECK-NEXT: std Z+5, r25
    // CHECK-NEXT: std Z+4, r24
    // CHECK-NEXT: ldi r24, 3
    // CHECK-NEXT: ldi r25, 4
    // CHECK-NEXT: std Z+3, r25
    // CHECK-NEXT: std Z+2, r24
    // CHECK-NEXT: ldi r24, 1
    // CHECK-NEXT: ldi r25, 2
    // CHECK-NEXT: std Z+1, r25
    // CHECK-NEXT: st  Z, r24
    // CHECK-NEXT: ret
    Array([1, 2, 3, 4, 5, 6, 7, 8, 9])
}

// CHECK-LABEL: return_pair
#[unsafe(no_mangle)]
extern "C" fn return_pair(x: i16, y: i16) -> Pair<i16, i16> {
    // CHECK:      movw    r18, r22
    // CHECK-NEXT: movw    r22, r24
    // CHECK-NEXT: movw    r24, r18
    // CHECK-NEXT: ret
    Pair { a: x, b: y }
}
