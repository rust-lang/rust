// Compiler:
//
// Run-time:
//   status: 0

#![feature(asm_const_ptr)]

// Test asm const ptr operands.
//
// The const pointers are only used as assembly operands, to additionally check that
// the symbol is correctly marked as used and not elided by the compiler or the linker.

fn main() {
    #[cfg(target_arch = "x86_64")]
    test::test();
}

#[cfg(target_arch = "x86_64")]
mod test {
    use std::arch::{asm, global_asm};

    global_asm!(
        ".global load_global_asm_basic",
        "load_global_asm_basic:",
        "mov rax, qword ptr [rip + {}]",
        "ret",
        const &0x1111_u64,
    );

    global_asm!(
        ".global load_global_asm_nested",
        "load_global_asm_nested:",
        "mov rax, qword ptr [rip + {}]",
        "ret",
        const &[0x2222_u64, 0x3333_u64][1],
    );

    static PRIVATE: u64 = 0x7777;

    global_asm!(
        ".global load_global_asm_static",
        "load_global_asm_static:",
        "mov rax, qword ptr [rip + {}]",
        "ret",
        const &PRIVATE,
    );

    extern "C" {
        fn load_global_asm_basic() -> u64;
        fn load_global_asm_nested() -> u64;
        fn load_global_asm_static() -> u64;
    }

    pub fn test() {
        unsafe {
            assert_eq!(load_global_asm_basic(), 0x1111);
            assert_eq!(load_global_asm_nested(), 0x3333);
            assert_eq!(load_global_asm_static(), 0x7777);
        }

        let basic: u64;
        unsafe { asm!("mov {}, qword ptr [rip + {}]", out(reg) basic, const &0x4444_u64) };
        assert_eq!(basic, 0x4444);

        let nested: u64;
        unsafe {
            asm!("mov {}, qword ptr [rip + {}]", out(reg) nested, const &[0x5555_u64, 0x6666][1])
        };
        assert_eq!(nested, 0x6666);

        static PRIVATE_INLINE: u64 = 0x8888;

        let static_: u64;
        unsafe { asm!("mov {}, qword ptr [rip + {}]", out(reg) static_, const &PRIVATE_INLINE) };
        assert_eq!(static_, 0x8888);
    }
}
