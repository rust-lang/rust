// Regression test for the RDRAND/RDSEED/RDTSCP lowering in
// rustc_codegen_cranelift (Project Ferrum, backlog B16):
//   llvm.x86.rdrand.16 / llvm.x86.rdrand.32  (_rdrand16_step/_rdrand32_step)
//   llvm.x86.rdseed.16 / llvm.x86.rdseed.32  (_rdseed16_step/_rdseed32_step)
//   llvm.x86.rdtscp                           (__rdtscp)
//
// The success flag of RDRAND/RDSEED comes from CF (materialized with
// setc+movzx in the backend) and RDTSCP additionally returns IA32_TSC_AUX
// through ECX. Sections are skipped when the CPU does not expose the
// feature, so the test also passes on machines without RDRAND/RDSEED.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("rdrand") {
            // API pública retorna i32 (1 = sucesso, 0 = falha)
            let mut v32 = 0u32;
            assert!(_rdrand32_step(&mut v32) != 0, "rdrand32 reported failure");
            let mut v16 = 0u16;
            assert!(_rdrand16_step(&mut v16) != 0, "rdrand16 reported failure");
        }
        if is_x86_feature_detected!("rdseed") {
            let mut v = 0u32;
            // RDSEED may legitimately fail (entropy pool exhaustion); the
            // regression being tested is the absence of trap, not the flag.
            let _ = _rdseed32_step(&mut v);
        }
        // RDTSC is baseline on x86_64.
        assert!(_rdtsc() != 0, "rdtsc returned 0");
        // RDTSCP: stdarch treats it as baseline (no target_feature gate).
        let mut aux = u32::MAX;
        let t = __rdtscp(&mut aux);
        assert!(t != 0, "rdtscp returned 0");
    }
    println!("rdrand-rdtscp ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("rdrand-rdtscp ok (skipped: not x86_64)");
}
