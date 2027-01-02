// Compiler:
//   status: success
//   stderr:
//
// Run-time:
//   status: 0

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod test {
    std::arch::global_asm!(
        ".global load_environ",
        "load_environ:",
        "mov rax, qword ptr [rip + {}@GOTPCREL]",
        "mov rax, qword ptr [rax]",
        "ret",
        sym environ,
    );

    unsafe extern "C" {
        static environ: *const *const u8;
        fn load_environ() -> *const *const u8;
    }

    pub fn test() {
        assert_eq!(unsafe { load_environ() }, unsafe { environ });
    }
}

fn main() {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    test::test();
}
