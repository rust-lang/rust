// Compiler:
//
// Run-time:
//   status: 0

#![feature(thread_local)]

// Test that TLS statics work.
//
// The TLS statics here are specifically only used as an assembly operand,
// to also test that the compiler and linker don't elide such symbols.

fn main() {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    test::test();
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod test {
    use std::arch::{asm, global_asm, naked_asm};

    #[thread_local]
    static TLS_GLOBAL_ASM: u64 = 0x9999;

    #[thread_local]
    static TLS_INLINE_ASM: u64 = 0xaaaa;

    #[thread_local]
    static TLS_NAKED_ASM: u64 = 0xbbbb;

    #[unsafe(naked)]
    extern "C" fn load_tls_naked_asm() -> u64 {
        naked_asm!("mov rax, qword ptr fs:[{}@TPOFF]", "ret", sym TLS_NAKED_ASM)
    }

    global_asm!(
        ".global load_tls_global_asm",
        "load_tls_global_asm:",
        "mov rax, qword ptr fs:[{}@TPOFF]",
        "ret",
        sym TLS_GLOBAL_ASM,
    );

    extern "C" {
        fn load_tls_global_asm() -> u64;
    }

    pub fn test() {
        unsafe {
            assert_eq!(load_tls_global_asm(), 0x9999);
        }

        let x: u64;
        unsafe { asm!("mov {}, qword ptr fs:[{}@TPOFF]", out(reg) x, sym TLS_INLINE_ASM) };
        assert_eq!(x, 0xaaaa);

        assert_eq!(load_tls_naked_asm(), 0xbbbb);
    }
}
