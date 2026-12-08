//@ add-minicore
//@ assembly-output: emit-asm
//
//@ revisions: X86_64_GNU X86_64_MSVC I686_GNU I686_MSVC
//@ [X86_64_GNU] compile-flags: -Copt-level=3 -Cllvm-args=-x86-asm-syntax=intel
//@ [X86_64_GNU] compile-flags: --target x86_64-pc-windows-gnu
//@ [X86_64_GNU] filecheck-flags: --check-prefix X86_64
//@ [X86_64_MSVC] compile-flags: -Copt-level=3 -Cllvm-args=-x86-asm-syntax=intel
//@ [X86_64_MSVC] compile-flags: --target x86_64-pc-windows-msvc
//@ [X86_64_MSVC] filecheck-flags: --check-prefix X86_64
//@ [I686_GNU] compile-flags: -Copt-level=3 -Cllvm-args=-x86-asm-syntax=intel
//@ [I686_GNU] compile-flags: --target i686-pc-windows-gnu
//@ [I686_GNU] filecheck-flags: --check-prefix I686
//@ [I686_MSVC] compile-flags: -Copt-level=3 -Cllvm-args=-x86-asm-syntax=intel
//@ [I686_MSVC] compile-flags: --target i686-pc-windows-msvc -Cforce-frame-pointers
//@ [I686_MSVC] filecheck-flags: --check-prefix I686
//@ needs-llvm-components: x86
#![feature(no_core, lang_items, intrinsics, rustc_attrs)]
#![no_core]
#![crate_type = "lib"]

// Check that the assembly that rustc generates matches what clang emits for
//
// ```c
// T function(va_list ap) {
//     return va_arg(ap, T);
// }
// ```

extern crate minicore;
#[cfg(target_arch = "x86")]
use minicore::arch::x86::x87_f80;
#[cfg(target_arch = "x86_64")]
use minicore::arch::x86_64::x87_f80;
use minicore::ffi::VaList;
use minicore::*;

// Using the `"C"` ABI for the test function here would make the ASM significantly more verbose on
// 32-bit x86; and this test is testing `next_arg`, not the C return ABI.
#[unsafe(no_mangle)]
unsafe fn read_f64(ap: &mut VaList<'_>) -> f64 {
    // CHECK-LABEL: read_f64:
    //
    // X86_64: mov rax, qword ptr [rcx]
    // X86_64-NEXT: lea rdx, [rax + 8]
    // X86_64-NEXT: mov qword ptr [rcx], rdx
    // X86_64-NEXT: movsd xmm0, qword ptr [rax]
    // X86_64-NEXT: ret
    //
    // I686: mov eax, dword ptr [ebp + 8]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 8]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: movsd xmm0, qword ptr [ecx]
    // I686-NEXT: pop ebp
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i32(ap: &mut VaList<'_>) -> i32 {
    // CHECK-LABEL: read_i32:
    //
    // X86_64: mov rax, qword ptr [rcx]
    // X86_64-NEXT: lea rdx, [rax + 8]
    // X86_64-NEXT: mov qword ptr [rcx], rdx
    // X86_64-NEXT: mov eax, dword ptr [rax]
    // X86_64-NEXT: ret
    //
    // I686: mov eax, dword ptr [ebp + 8]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 4]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: mov eax, dword ptr [ecx]
    // I686-NEXT: pop ebp
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_i64(ap: &mut VaList<'_>) -> i64 {
    // CHECK-LABEL: read_i64:
    //
    // X86_64: mov rax, qword ptr [rcx]
    // X86_64-NEXT: lea rdx, [rax + 8]
    // X86_64-NEXT: mov qword ptr [rcx], rdx
    // X86_64-NEXT: mov rax, qword ptr [rax]
    // X86_64-NEXT: ret
    //
    // I686: mov eax, dword ptr [ebp + 8]
    // I686-NEXT: mov ecx, dword ptr [eax]
    // I686-NEXT: lea edx, [ecx + 8]
    // I686-NEXT: mov dword ptr [eax], edx
    // I686-NEXT: mov eax, dword ptr [ecx]
    // I686-NEXT: mov edx, dword ptr [ecx + 4]
    // I686-NEXT: pop ebp
    // I686-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
#[cfg(target_pointer_width = "64")]
unsafe extern "C" fn read_i128(ap: &mut VaList<'_>) -> i128 {
    // X86_64-LABEL: read_i128:
    //
    // X86_64: mov rax, qword ptr [rcx]
    // X86_64-NEXT: lea rdx, [rax + 8]
    // X86_64-NEXT: mov qword ptr [rcx], rdx
    // X86_64-NEXT: mov rax, qword ptr [rax]
    // X86_64-NEXT: movaps xmm0, xmmword ptr [rax]
    // X86_64-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_x87_f80(ap: &mut VaList<'_>) -> x87_f80 {
    // CHECK-LABEL: read_x87_f80:
    //
    // X86_64: mov rax, rcx
    // X86_64-NEXT: mov rcx, qword ptr [rdx]
    // X86_64-NEXT: lea r8, [rcx + 8]
    // X86_64-NEXT: mov qword ptr [rdx], r8
    // X86_64-NEXT: mov rcx, qword ptr [rcx]
    // X86_64-NEXT: movaps xmm0, xmmword ptr [rcx]
    // X86_64-NEXT: movaps xmmword ptr [rax], xmm0
    // X86_64-NEXT: ret
    //
    // I686_GNU: mov eax, dword ptr [ebp + 8]
    // I686_GNU-NEXT: mov ecx, dword ptr [eax]
    // I686_GNU-NEXT: lea edx, [ecx + 12]
    // I686_GNU-NEXT: mov dword ptr [eax], edx
    // I686_GNU-NEXT: fld tbyte ptr [ecx]
    // I686_GNU-NEXT: pop ebp
    // I686_GNU-NEXT: ret
    //
    // I686_MSVC: mov ecx, dword ptr [ebp + 12]
    // I686_MSVC-NEXT: mov eax, dword ptr [ebp + 8]
    // I686_MSVC-NEXT: mov edx, dword ptr [ecx]
    // I686_MSVC-NEXT: lea esi, [edx + 16]
    // I686_MSVC-NEXT: mov dword ptr [ecx], esi
    // I686_MSVC-NEXT: movsd xmm0, qword ptr [edx]
    // I686_MSVC-NEXT: movsd xmm1, qword ptr [edx + 8]
    // I686_MSVC-NEXT: movsd qword ptr [eax + 8], xmm1
    // I686_MSVC-NEXT: movsd qword ptr [eax], xmm0
    // I686_MSVC-NEXT: pop esi
    // I686_MSVC-NEXT: pop ebp
    // I686_MSVC-NEXT: ret
    ap.next_arg()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn read_ptr(ap: &mut VaList<'_>) -> *const u8 {
    // X86_64: read_ptr = read_i64
    // I686: _read_ptr = _read_i32
    ap.next_arg()
}
