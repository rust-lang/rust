//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: X86_64 X86_64_GNUX32 I686
//@ [X86_64] compile-flags: --target x86_64-unknown-linux-gnu
//@ [X86_64_GNUX32] compile-flags: --target x86_64-unknown-linux-gnux32
//@ [I686] compile-flags: --target i686-unknown-linux-gnu
//@ compile-flags: -Copt-level=3 -Cllvm-args=-x86-asm-syntax=intel
//@ compile-flags: -Crelocation-model=static -Cforce-unwind-tables=no
//@ needs-llvm-components: x86
//@ min-llvm-version: 23
#![feature(no_core, lang_items, intrinsics, rustc_attrs, f16, f128)]
#![no_core]
#![crate_type = "lib"]

// Check that the assembly that rustc generates matches what clang emits.

extern crate minicore;
#[cfg(target_arch = "x86")]
use minicore::arch::x86::x87_f80;
#[cfg(target_arch = "x86_64")]
use minicore::arch::x86_64::x87_f80;
use minicore::ffi::VaList;
use minicore::num::Complex;
use minicore::*;

// Using the `"C"` ABI for the test function here would make the ASM significantly more verbose on
// 32-bit x86; and this test is testing `next_arg`, not the C return ABI.
#[unsafe(no_mangle)]
unsafe fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64

    // X86_64: mov     ecx, dword ptr [rdi + 4]
    // X86_64-NEXT: cmp     rcx, 160
    // X86_64-NEXT: ja      .LBB0_2
    // X86_64-NEXT: mov     rax, rcx
    // X86_64-NEXT: add     rax, qword ptr [rdi + 16]
    // X86_64-NEXT: add     ecx, 16
    // X86_64-NEXT: mov     dword ptr [rdi + 4], ecx
    // X86_64-NEXT: movsd   xmm0, qword ptr [rax]
    // X86_64-NEXT: ret
    // X86_64-NEXT: .LBB0_2:
    // X86_64-NEXT: mov     rax, qword ptr [rdi + 8]
    // X86_64-NEXT: lea     rcx, [rax + 8]
    // X86_64-NEXT: mov     qword ptr [rdi + 8], rcx
    // X86_64-NEXT: movsd   xmm0, qword ptr [rax]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov     ecx, dword ptr [edi + 4]
    // X86_64_GNUX32-NEXT: cmp     ecx, 160
    // X86_64_GNUX32-NEXT: ja      .LBB0_2
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: add     eax, ecx
    // X86_64_GNUX32-NEXT: add     ecx, 16
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi + 4], ecx
    // X86_64_GNUX32-NEXT: movsd   xmm0, qword ptr [eax]
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: .LBB0_2:
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: lea     ecx, [rax + 8]
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: movsd   xmm0, qword ptr [eax]
    // X86_64_GNUX32-NEXT: ret

    // I686: mov eax, dword ptr [esp + 4]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 8]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: movsd xmm0, qword ptr [ecx]
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_f128(ap: &mut VaList<'_>) -> f128 {
    // CHECK-LABEL: read_f128

    // X86_64:          mov ecx, dword ptr [rdi + 4]
    // X86_64-NEXT:     cmp rcx, 160
    // X86_64-NEXT:     ja  .LBB1_2
    // X86_64-NEXT:     mov rax, rcx
    // X86_64-NEXT:     add rax, qword ptr [rdi + 16]
    // X86_64-NEXT:     add ecx, 16
    // X86_64-NEXT:     mov dword ptr [rdi + 4], ecx
    // X86_64-NEXT:     movaps  xmm0, xmmword ptr [rax]
    // X86_64-NEXT:     ret
    // X86_64-NEXT: .LBB1_2:
    // X86_64-NEXT:     mov rax, qword ptr [rdi + 8]
    // X86_64-NEXT:     add rax, 15
    // X86_64-NEXT:     and rax, -16
    // X86_64-NEXT:     lea rcx, [rax + 16]
    // X86_64-NEXT:     mov qword ptr [rdi + 8], rcx
    // X86_64-NEXT:     movaps  xmm0, xmmword ptr [rax]
    // X86_64-NEXT:     ret

    // I686: mov ecx, dword ptr [esp + 12]
    // I686-NEXT: mov eax, dword ptr [esp + 8]
    // I686-NEXT: mov edx, dword ptr [ecx]
    // I686-NEXT: add edx, 15
    // I686-NEXT: and edx, -16
    // I686-NEXT: lea esi, [edx + 16]
    // I686-NEXT: mov dword ptr [ecx], esi
    // I686-NEXT: movaps  xmm0, xmmword ptr [edx]
    // I686-NEXT: movaps  xmmword ptr [eax], xmm0
    // I686-NEXT: pop esi
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32
    //
    // X86_64: mov     ecx, dword ptr [rdi]
    // X86_64-NEXT: cmp     rcx, 40
    // X86_64-NEXT: ja      .LBB2_2
    // X86_64-NEXT: mov     rax, rcx
    // X86_64-NEXT: add     rax, qword ptr [rdi + 16]
    // X86_64-NEXT: add     ecx, 8
    // X86_64-NEXT: mov     dword ptr [rdi], ecx
    // X86_64-NEXT: mov     eax, dword ptr [rax]
    // X86_64-NEXT: ret
    // X86_64-NEXT: .LBB2_2:
    // X86_64-NEXT: mov     rax, qword ptr [rdi + 8]
    // X86_64-NEXT: lea     rcx, [rax + 8]
    // X86_64-NEXT: mov     qword ptr [rdi + 8], rcx
    // X86_64-NEXT: mov     eax, dword ptr [rax]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov     ecx, dword ptr [edi]
    // X86_64_GNUX32-NEXT: cmp     ecx, 40
    // X86_64_GNUX32-NEXT: ja      .LBB2_2
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: add     eax, ecx
    // X86_64_GNUX32-NEXT: add     ecx, 8
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi], ecx
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [eax]
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: .LBB2_2:
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: lea     ecx, [rax + 8]
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [eax]
    // X86_64_GNUX32-NEXT: ret

    // I686: mov eax, dword ptr [esp + 4]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 4]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: mov eax, dword ptr [ecx]
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64

    // X86_64: mov     ecx, dword ptr [rdi]
    // X86_64-NEXT: cmp     rcx, 40
    // X86_64-NEXT: ja      .LBB3_2
    // X86_64-NEXT: mov     rax, rcx
    // X86_64-NEXT: add     rax, qword ptr [rdi + 16]
    // X86_64-NEXT: add     ecx, 8
    // X86_64-NEXT: mov     dword ptr [rdi], ecx
    // X86_64-NEXT: mov     rax, qword ptr [rax]
    // X86_64-NEXT: ret
    // X86_64-NEXT: .LBB3_2:
    // X86_64-NEXT: mov     rax, qword ptr [rdi + 8]
    // X86_64-NEXT: lea     rcx, [rax + 8]
    // X86_64-NEXT: mov     qword ptr [rdi + 8], rcx
    // X86_64-NEXT: mov     rax, qword ptr [rax]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov     ecx, dword ptr [edi]
    // X86_64_GNUX32-NEXT: cmp     ecx, 40
    // X86_64_GNUX32-NEXT: ja      .LBB3_2
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: add     eax, ecx
    // X86_64_GNUX32-NEXT: add     ecx, 8
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi], ecx
    // X86_64_GNUX32-NEXT: mov     rax, qword ptr [eax]
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: .LBB3_2:
    // X86_64_GNUX32-NEXT: mov     eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: lea     ecx, [rax + 8]
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: mov     rax, qword ptr [eax]
    // X86_64_GNUX32-NEXT: ret

    // I686: mov eax, dword ptr [esp + 4]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 8]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: mov eax, dword ptr [ecx]
    // I686-NEXT: mov edx, dword ptr [ecx + 4]
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_arch = "x86_64")]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // X86_64-LABEL: read_i128
    //
    // X86_64: mov eax, dword ptr [rdi]
    // X86_64-NEXT: cmp rax, 32
    // X86_64-NEXT: ja  .LBB4_2
    // X86_64-NEXT: mov rcx, rax
    // X86_64-NEXT: add rcx, qword ptr [rdi + 16]
    // X86_64-NEXT: add eax, 16
    // X86_64-NEXT: mov dword ptr [rdi], eax
    // X86_64-NEXT: mov rax, qword ptr [rcx]
    // X86_64-NEXT: mov rdx, qword ptr [rcx + 8]
    // X86_64-NEXT: ret
    // X86_64-NEXT: .LBB4_2:
    // X86_64-NEXT: mov     rcx, qword ptr [rdi + 8]
    // X86_64-NEXT: add     rcx, 15
    // X86_64-NEXT: and     rcx, -16
    // X86_64-NEXT: lea     rax, [rcx + 16]
    // X86_64-NEXT: mov     qword ptr [rdi + 8], rax
    // X86_64-NEXT: mov     rax, qword ptr [rcx]
    // X86_64-NEXT: mov     rdx, qword ptr [rcx + 8]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov     eax, dword ptr [edi]
    // X86_64_GNUX32-NEXT: cmp     eax, 32
    // X86_64_GNUX32-NEXT: ja      .LBB4_2
    // X86_64_GNUX32-NEXT: mov     ecx, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: add     ecx, eax
    // X86_64_GNUX32-NEXT: add     eax, 16
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi], eax
    // X86_64_GNUX32-NEXT: mov     rax, qword ptr [ecx]
    // X86_64_GNUX32-NEXT: mov     rdx, qword ptr [ecx + 8]
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: .LBB4_2:
    // X86_64_GNUX32-NEXT: mov     ecx, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: add     ecx, 15
    // X86_64_GNUX32-NEXT: and     ecx, -16
    // X86_64_GNUX32-NEXT: lea     eax, [rcx + 16]
    // X86_64_GNUX32-NEXT: mov     dword ptr [edi + 8], eax
    // X86_64_GNUX32-NEXT: mov     rax, qword ptr [ecx]
    // X86_64_GNUX32-NEXT: mov     rdx, qword ptr [ecx + 8]
    // X86_64_GNUX32-NEXT: ret

    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_x87_f80(ap: &mut VaList<'_>) -> x87_f80 {
    // CHECK-LABEL: read_x87_f80

    // X86_64:      mov rax, qword ptr [rdi + 8]
    // X86_64-NEXT: add rax, 15
    // X86_64-NEXT: and rax, -16
    // X86_64-NEXT: lea rcx, [rax + 16]
    // X86_64-NEXT: mov qword ptr [rdi + 8], rcx
    // X86_64-NEXT: fld tbyte ptr [rax]
    // X86_64-NEXT: ret

    // X86_64_GNUX32:      mov eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: add eax, 15
    // X86_64_GNUX32-NEXT: and eax, -16
    // X86_64_GNUX32-NEXT: lea ecx, [rax + 16]
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: fld tbyte ptr [eax]
    // X86_64_GNUX32-NEXT: ret

    // I686:      mov eax, dword ptr [esp + 4]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 12]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: fld tbyte ptr [ecx]
    // I686-NEXT: ret
    ap.next_arg()
}

unsafe extern "C" {
    safe fn sink(_: i32, _: ...);
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f32(c: &Complex<f32>) {
    // CHECK-LABEL: pass_complex_f32

    // X86_64: movsd xmm0, qword ptr [rdi]
    // X86_64-NEXT: xor edi, edi
    // X86_64-NEXT: mov esi, 42
    // X86_64-NEXT: mov al, 1
    // X86_64-NEXT: jmp sink

    // X86_64_GNUX32: movsd xmm0, qword ptr [edi]
    // X86_64_GNUX32-NEXT: xor edi, edi
    // X86_64_GNUX32-NEXT: mov esi, 42
    // X86_64_GNUX32-NEXT: mov al, 1
    // X86_64_GNUX32-NEXT: jmp sink

    // I686: sub esp, 28
    // I686-NEXT: mov eax, dword ptr [esp + 32]
    // I686-NEXT: movsd xmm0, qword ptr [eax]
    // I686-NEXT: movsd qword ptr [esp + 16], xmm0
    // I686-NEXT: movsd qword ptr [esp + 8], xmm0
    // I686-NEXT: mov dword ptr [esp + 4], 42
    // I686-NEXT: mov dword ptr [esp], 0
    // I686-NEXT: call sink
    // I686-NEXT: add esp, 28
    // I686-NEXT: ret
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f64(c: &Complex<f64>) {
    // CHECK-LABEL: pass_complex_f64

    // X86_64: movsd xmm0, qword ptr [rdi]
    // X86_64-NEXT: movsd xmm1, qword ptr [rdi + 8]
    // X86_64-NEXT: xor edi, edi
    // X86_64-NEXT: mov esi, 42
    // X86_64-NEXT: mov al, 2
    // X86_64-NEXT: jmp sink

    // X86_64_GNUX32: movsd xmm0, qword ptr [edi]
    // X86_64_GNUX32-NEXT: movsd xmm1, qword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: xor edi, edi
    // X86_64_GNUX32-NEXT: mov esi, 42
    // X86_64_GNUX32-NEXT: mov al, 2
    // X86_64_GNUX32-NEXT: jmp sink

    // I686: sub esp, 60
    // I686-NEXT: mov eax, dword ptr [esp + 64]
    // I686-NEXT: movups xmm0, xmmword ptr [eax]
    // I686-NEXT: movaps xmmword ptr [esp + 32], xmm0
    // I686-NEXT: movsd xmm0, qword ptr [esp + 32]
    // I686-NEXT: movsd xmm1, qword ptr [esp + 40]
    // I686-NEXT: movsd qword ptr [esp + 16], xmm1
    // I686-NEXT: movsd qword ptr [esp + 8], xmm0
    // I686-NEXT: mov dword ptr [esp + 4], 42
    // I686-NEXT: mov dword ptr [esp], 0
    // I686-NEXT: call sink
    // I686-NEXT: add esp, 60
    // I686-NEXT: ret
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_f128(c: &Complex<f128>) {
    // CHECK-LABEL: pass_complex_f128

    // X86_64: sub rsp, 72
    // X86_64-NEXT: movaps xmm0, xmmword ptr [rdi]
    // X86_64-NEXT: movaps xmm1, xmmword ptr [rdi + 16]
    // X86_64-NEXT: movaps xmmword ptr [rsp + 32], xmm0
    // X86_64-NEXT: movaps xmmword ptr [rsp + 48], xmm1
    // X86_64-NEXT: movaps xmmword ptr [rsp + 16], xmm1
    // X86_64-NEXT: movaps xmm0, xmmword ptr [rsp + 32]
    // X86_64-NEXT: movaps xmmword ptr [rsp], xmm0
    // X86_64-NEXT: xor edi, edi
    // X86_64-NEXT: mov esi, 42
    // X86_64-NEXT: xor eax, eax
    // X86_64-NEXT: call sink
    // X86_64-NEXT: add rsp, 72
    // X86_64-NEXT: ret

    // X86_64_GNUX32: sub esp, 72
    // X86_64_GNUX32-NEXT: movaps xmm0, xmmword ptr [edi]
    // X86_64_GNUX32-NEXT: movaps xmm1, xmmword ptr [edi + 16]
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [esp + 32], xmm0
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [esp + 48], xmm1
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [esp + 16], xmm1
    // X86_64_GNUX32-NEXT: movaps xmm0, xmmword ptr [esp + 32]
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [esp], xmm0
    // X86_64_GNUX32-NEXT: xor edi, edi
    // X86_64_GNUX32-NEXT: mov esi, 42
    // X86_64_GNUX32-NEXT: xor eax, eax
    // X86_64_GNUX32-NEXT: call sink
    // X86_64_GNUX32-NEXT: add esp, 72
    // X86_64_GNUX32-NEXT: ret

    // I686: sub esp, 92
    // I686-NEXT: mov eax, dword ptr [esp + 96]
    // I686-NEXT: movaps xmm0, xmmword ptr [eax]
    // I686-NEXT: movaps xmm1, xmmword ptr [eax + 16]
    // I686-NEXT: movaps xmmword ptr [esp + 48], xmm0
    // I686-NEXT: movaps xmmword ptr [esp + 64], xmm1
    // I686-NEXT: movaps xmm0, xmmword ptr [esp + 48]
    // I686-NEXT: movaps xmm1, xmmword ptr [esp + 64]
    // I686-NEXT: movaps xmmword ptr [esp + 32], xmm1
    // I686-NEXT: movaps xmmword ptr [esp + 16], xmm0
    // I686-NEXT: mov dword ptr [esp + 4], 42
    // I686-NEXT: mov dword ptr [esp], 0
    // I686-NEXT: call sink
    // I686-NEXT: add esp, 92
    // I686-NEXT: ret
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
extern "C" fn pass_complex_x87_f80(c: &Complex<x87_f80>) {
    // CHECK-LABEL: pass_complex_x87_f80

    // X86_64: sub rsp, 40
    // X86_64-NEXT: movaps xmm0, xmmword ptr [rdi]
    // X86_64-NEXT: movaps xmm1, xmmword ptr [rdi + 16]
    // X86_64-NEXT: movaps xmmword ptr [rsp + 16], xmm1
    // X86_64-NEXT: movaps xmmword ptr [rsp], xmm0
    // X86_64-NEXT: xor edi, edi
    // X86_64-NEXT: mov esi, 42
    // X86_64-NEXT: xor eax, eax
    // X86_64-NEXT: call sink
    // X86_64-NEXT: add rsp, 40
    // X86_64-NEXT: ret

    // X86_64_GNUX32: sub esp, 40
    // X86_64_GNUX32-NEXT: movaps xmm0, xmmword ptr [edi]
    // X86_64_GNUX32-NEXT: movaps xmm1, xmmword ptr [edi + 16]
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [esp + 16], xmm1
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [esp], xmm0
    // X86_64_GNUX32-NEXT: xor edi, edi
    // X86_64_GNUX32-NEXT: mov esi, 42
    // X86_64_GNUX32-NEXT: xor eax, eax
    // X86_64_GNUX32-NEXT: call sink
    // X86_64_GNUX32-NEXT: add esp, 40
    // X86_64_GNUX32-NEXT: ret

    // I686: sub esp, 44
    // I686-NEXT: mov eax, dword ptr [esp + 48]
    // I686-NEXT: movsd xmm0, qword ptr [eax + 16]
    // I686-NEXT: movsd qword ptr [esp + 24], xmm0
    // I686-NEXT: movsd xmm0, qword ptr [eax]
    // I686-NEXT: movsd xmm1, qword ptr [eax + 8]
    // I686-NEXT: movsd qword ptr [esp + 16], xmm1
    // I686-NEXT: movsd qword ptr [esp + 8], xmm0
    // I686-NEXT: mov dword ptr [esp + 4], 42
    // I686-NEXT: mov dword ptr [esp], 0
    // I686-NEXT: call sink
    // I686-NEXT: add esp, 44
    // I686-NEXT: ret
    sink(0, 42i32, *c)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f16(ap: &mut VaList<'_>) -> Complex<f16> {
    // CHECK-LABEL: read_complex_f16
    // X86_64: mov ecx, dword ptr [rdi + 4]
    // X86_64-NEXT: cmp rcx, 160
    // X86_64-NEXT: ja {{\.LBB[0-9]+_2}}
    // X86_64-NEXT: mov rax, rcx
    // X86_64-NEXT: add rax, qword ptr [rdi + 16]
    // X86_64-NEXT: add ecx, 16
    // X86_64-NEXT: mov dword ptr [rdi + 4], ecx
    // X86_64-NEXT: movss xmm0, dword ptr [rax]
    // X86_64-NEXT: ret
    // X86_64-NEXT: {{\.LBB[0-9]+_2}}:
    // X86_64-NEXT: mov rax, qword ptr [rdi + 8]
    // X86_64-NEXT: lea rcx, [rax + 8]
    // X86_64-NEXT: mov qword ptr [rdi + 8], rcx
    // X86_64-NEXT: movss xmm0, dword ptr [rax]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov ecx, dword ptr [edi + 4]
    // X86_64_GNUX32-NEXT: cmp ecx, 160
    // X86_64_GNUX32-NEXT: ja {{\.LBB[0-9]+_2}}
    // X86_64_GNUX32-NEXT: mov eax, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: add eax, ecx
    // X86_64_GNUX32-NEXT: add ecx, 16
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 4], ecx
    // X86_64_GNUX32-NEXT: movss xmm0, dword ptr [eax]
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: {{\.LBB[0-9]+_2}}:
    // X86_64_GNUX32-NEXT: mov eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: lea ecx, [rax + 8]
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: movss xmm0, dword ptr [eax]
    // X86_64_GNUX32-NEXT: ret

    // I686: mov eax, dword ptr [esp + 4]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 4]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: movss xmm0, dword ptr [ecx]
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f32(ap: &mut VaList<'_>) -> Complex<f32> {
    // CHECK-LABEL: read_complex_f32
    // X86_64: mov ecx, dword ptr [rdi + 4]
    // X86_64-NEXT: cmp rcx, 160
    // X86_64-NEXT: ja {{\.LBB[0-9]+_2}}
    // X86_64-NEXT: mov rax, rcx
    // X86_64-NEXT: add rax, qword ptr [rdi + 16]
    // X86_64-NEXT: add ecx, 16
    // X86_64-NEXT: mov dword ptr [rdi + 4], ecx
    // X86_64-NEXT: movsd xmm0, qword ptr [rax]
    // X86_64-NEXT: ret
    // X86_64-NEXT: {{\.LBB[0-9]+_2}}:
    // X86_64-NEXT: mov rax, qword ptr [rdi + 8]
    // X86_64-NEXT: lea rcx, [rax + 8]
    // X86_64-NEXT: mov qword ptr [rdi + 8], rcx
    // X86_64-NEXT: movsd xmm0, qword ptr [rax]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov ecx, dword ptr [edi + 4]
    // X86_64_GNUX32-NEXT: cmp ecx, 160
    // X86_64_GNUX32-NEXT: ja {{\.LBB[0-9]+_2}}
    // X86_64_GNUX32-NEXT: mov eax, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: add eax, ecx
    // X86_64_GNUX32-NEXT: add ecx, 16
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 4], ecx
    // X86_64_GNUX32-NEXT: movsd xmm0, qword ptr [eax]
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: {{\.LBB[0-9]+_2}}:
    // X86_64_GNUX32-NEXT: mov eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: lea ecx, [rax + 8]
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: movsd xmm0, qword ptr [eax]
    // X86_64_GNUX32-NEXT: ret

    // I686: mov eax, dword ptr [esp + 4]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 8]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: mov eax, dword ptr [ecx]
    // I686-NEXT: mov edx, dword ptr [ecx + 4]
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f64(ap: &mut VaList<'_>) -> Complex<f64> {
    // CHECK-LABEL: read_complex_f64
    // X86_64: mov eax, dword ptr [rdi + 4]
    // X86_64-NEXT: cmp rax, 144
    // X86_64-NEXT: ja {{\.LBB[0-9]+_2}}
    // X86_64-NEXT: mov rcx, qword ptr [rdi + 16]
    // X86_64-NEXT: movsd xmm0, qword ptr [rcx + rax]
    // X86_64-NEXT: movsd xmm1, qword ptr [rcx + rax + 16]
    // X86_64-NEXT: add eax, 32
    // X86_64-NEXT: mov dword ptr [rdi + 4], eax
    // X86_64-NEXT: ret
    // X86_64-NEXT: {{\.LBB[0-9]+_2}}:
    // X86_64-NEXT: mov rax, qword ptr [rdi + 8]
    // X86_64-NEXT: lea rcx, [rax + 16]
    // X86_64-NEXT: mov qword ptr [rdi + 8], rcx
    // X86_64-NEXT: movsd xmm0, qword ptr [rax]
    // X86_64-NEXT: movsd xmm1, qword ptr [rax + 8]
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov eax, dword ptr [edi + 4]
    // X86_64_GNUX32-NEXT: cmp eax, 144
    // X86_64_GNUX32-NEXT: ja {{\.LBB[0-9]+_2}}
    // X86_64_GNUX32-NEXT: mov ecx, dword ptr [edi + 12]
    // X86_64_GNUX32-NEXT: movsd xmm0, qword ptr [ecx + eax]
    // X86_64_GNUX32-NEXT: movsd xmm1, qword ptr [ecx + eax + 16]
    // X86_64_GNUX32-NEXT: add eax, 32
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 4], eax
    // X86_64_GNUX32-NEXT: ret
    // X86_64_GNUX32-NEXT: {{\.LBB[0-9]+_2}}:
    // X86_64_GNUX32-NEXT: mov eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: lea ecx, [rax + 16]
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: movsd xmm0, qword ptr [eax]
    // X86_64_GNUX32-NEXT: movsd xmm1, qword ptr [eax + 8]
    // X86_64_GNUX32-NEXT: ret

    // I686: mov ecx, dword ptr [esp + 12]
    // I686-NEXT: mov eax, dword ptr [esp + 8]
    // I686-NEXT: mov edx, dword ptr [ecx]
    // I686-NEXT: lea esi, [edx + 16]
    // I686-NEXT: mov dword ptr [ecx], esi
    // I686-NEXT: movsd xmm0, qword ptr [edx]
    // I686-NEXT: movsd xmm1, qword ptr [edx + 8]
    // I686-NEXT: movsd qword ptr [eax + 8], xmm1
    // I686-NEXT: movsd qword ptr [eax], xmm0
    // I686-NEXT: pop esi
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_f128(ap: &mut VaList<'_>) -> Complex<f128> {
    // CHECK-LABEL: read_complex_f128
    // X86_64: mov rax, rdi
    // X86_64-NEXT: mov rcx, qword ptr [rsi + 8]
    // X86_64-NEXT: add rcx, 15
    // X86_64-NEXT: and rcx, -16
    // X86_64-NEXT: lea rdx, [rcx + 32]
    // X86_64-NEXT: mov qword ptr [rsi + 8], rdx
    // X86_64-NEXT: movaps xmm0, xmmword ptr [rcx]
    // X86_64-NEXT: movaps xmm1, xmmword ptr [rcx + 16]
    // X86_64-NEXT: movaps xmmword ptr [rdi + 16], xmm1
    // X86_64-NEXT: movaps xmmword ptr [rdi], xmm0
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov rax, rdi
    // X86_64_GNUX32-NEXT: mov ecx, dword ptr [esi + 8]
    // X86_64_GNUX32-NEXT: add ecx, 15
    // X86_64_GNUX32-NEXT: and ecx, -16
    // X86_64_GNUX32-NEXT: lea edx, [rcx + 32]
    // X86_64_GNUX32-NEXT: mov dword ptr [esi + 8], edx
    // X86_64_GNUX32-NEXT: movaps xmm0, xmmword ptr [ecx]
    // X86_64_GNUX32-NEXT: movaps xmm1, xmmword ptr [ecx + 16]
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [eax + 16], xmm1
    // X86_64_GNUX32-NEXT: movaps xmmword ptr [eax], xmm0
    // X86_64_GNUX32-NEXT: ret

    // I686: mov ecx, dword ptr [esp + 12]
    // I686-NEXT: mov eax, dword ptr [esp + 8]
    // I686-NEXT: mov edx, dword ptr [ecx]
    // I686-NEXT: add edx, 15
    // I686-NEXT: and edx, -16
    // I686-NEXT: lea esi, [edx + 32]
    // I686-NEXT: mov dword ptr [ecx], esi
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_complex_x87_f80(ap: &mut VaList<'_>) -> Complex<x87_f80> {
    // CHECK-LABEL: read_complex_x87_f80
    // X86_64: mov rax, qword ptr [rdi + 8]
    // X86_64-NEXT: add rax, 15
    // X86_64-NEXT: and rax, -16
    // X86_64-NEXT: lea rcx, [rax + 32]
    // X86_64-NEXT: mov qword ptr [rdi + 8], rcx
    // X86_64-NEXT: fld tbyte ptr [rax]
    // X86_64-NEXT: fld tbyte ptr [rax + 16]
    // X86_64-NEXT: fxch st(1)
    // X86_64-NEXT: ret

    // X86_64_GNUX32: mov eax, dword ptr [edi + 8]
    // X86_64_GNUX32-NEXT: add eax, 15
    // X86_64_GNUX32-NEXT: and eax, -16
    // X86_64_GNUX32-NEXT: lea ecx, [rax + 32]
    // X86_64_GNUX32-NEXT: mov dword ptr [edi + 8], ecx
    // X86_64_GNUX32-NEXT: fld tbyte ptr [eax]
    // X86_64_GNUX32-NEXT: fld tbyte ptr [eax + 16]
    // X86_64_GNUX32-NEXT: fxch st(1)
    // X86_64_GNUX32-NEXT: ret

    // I686: mov ecx, dword ptr [esp + 12]
    // I686-NEXT: mov eax, dword ptr [esp + 8]
    // I686-NEXT: mov edx, dword ptr [ecx]
    // I686-NEXT: lea esi, [edx + 24]
    // I686-NEXT: mov dword ptr [ecx], esi
    // I686-NEXT: movsd xmm0, qword ptr [edx + 16]
    // I686-NEXT: movsd qword ptr [eax + 16], xmm0
    // I686-NEXT: movsd xmm0, qword ptr [edx]
    // I686-NEXT: movsd xmm1, qword ptr [edx + 8]
    // I686-NEXT: movsd qword ptr [eax + 8], xmm1
    // I686-NEXT: movsd qword ptr [eax], xmm0
    // I686-NEXT: pop esi
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // X86_64: read_ptr = read_i64
    // X86_64_GNUX32: read_ptr = read_i32
    // I686: read_ptr = read_i32
    ap.next_arg()
}
