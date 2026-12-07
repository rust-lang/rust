//@ assembly-output: emit-asm
//@ compile-flags: --crate-type=lib -C opt-level=3 -C llvm-args=-x86-asm-syntax=intel
//@ only-x86_64
//@ ignore-sgx

// Regression test for <https://github.com/rust-lang/rust/issues/72343>.
// Previously LLVM tail-duplicated the loop header into the `b = f()` branch,
// emitting a redundant `xor eax, eax; test eax, eax; jne ...` sequence.

// CHECK-LABEL: foo:
#[unsafe(no_mangle)]
pub fn foo(f: fn() -> i32) {
    // CHECK: xor [[REG1:e[a-z0-9]+]], [[REG1]]
    // CHECK-NEXT: {{\.?LBB}}
    // CHECK: xor [[REG2:e[a-z0-9]+]], [[REG2]]
    // CHECK-NEXT: jmp
    // CHECK: ret
    let mut a = f();
    let mut b = f();

    loop {
        if a != 0 && b == 0 {
            a = f();
        } else if a == 0 && b != 0 {
            b = f();
        } else {
            return;
        }
    }
}
