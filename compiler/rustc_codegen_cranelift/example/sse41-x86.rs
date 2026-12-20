// Regression test for SSE4.1 lowering in rustc_codegen_cranelift
// (Project Ferrum, backlog B17, batch sse41):
//   llvm.x86.sse41.{dpps,dppd,insertps,mpsadbw,phminposuw}
//
// Semantics (Intel SDM + hardware verification, see Project Ferrum
// documentation/sse41-semantica.md):
// - dpps/dppd compute a dot product selected by imm8 (bits[3:0] broadcast
//   mask, bits[7:4] condition mask); with imm8 = 0xFF the full dot product
//   is broadcast to every lane;
// - insertps imm8 = 0x00 inserts the low single of the second operand into
//   lane 0 of the first, leaving the other lanes untouched;
// - mpsadbw sums absolute byte differences over a window selected by the
//   low 3 bits of imm8; identical operands yield all-zero words;
// - phminposuw stores the horizontal minimum of the unsigned words in word
//   0 and the index of that minimum in word 1, zeroing the rest.
//
// The imm8 immediates are compile-time constants (const generics), baked
// into the inline-asm template by the backend.
//
// The sections are skipped when the CPU does not expose SSE4.1.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_dot_products() {
    // dpps: 1*10 + 2*20 + 3*30 + 4*40 = 300, broadcast to all lanes (0xFF).
    let a = _mm_set_ps(4.0, 3.0, 2.0, 1.0); // lanes [1, 2, 3, 4]
    let b = _mm_set_ps(40.0, 30.0, 20.0, 10.0); // lanes [10, 20, 30, 40]
    let r = _mm_dp_ps::<0xFF>(a, b);
    let mut v = [0f32; 4];
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [300.0, 300.0, 300.0, 300.0], "dpps full dot product");

    // dppd: 1*10 + 3*30 = 100, broadcast to both lanes (0xFF).
    let da = _mm_set_pd(3.0, 1.0); // lanes [1, 3]
    let db = _mm_set_pd(30.0, 10.0); // lanes [10, 30]
    let r = _mm_dp_pd::<0xFF>(da, db);
    let mut d = [0f64; 2];
    _mm_storeu_pd(d.as_mut_ptr() as *mut _, r);
    assert_eq!(d, [100.0, 100.0], "dppd full dot product");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_insertps() {
    // imm8 = 0x00: insert y's low single into x lane 0, keep x[1..4].
    let x = _mm_set_ps(40.0, 30.0, 20.0, 10.0); // [10, 20, 30, 40]
    let y = _mm_set_ps(400.0, 300.0, 200.0, 100.0); // [100, ...]
    let r = _mm_insert_ps::<0x00>(x, y);
    let mut v = [0f32; 4];
    _mm_storeu_ps(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [100.0, 20.0, 30.0, 40.0], "insertps lane 0");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_mpsadbw() {
    // Identical operands: every absolute difference is zero.
    let a = _mm_set1_epi8(7);
    let r = _mm_mpsadbw_epu8::<0>(a, a);
    let mut v = [0i16; 8];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [0; 8], "mpsadbw identical operands must be zero");

    // Constant operands 5 vs 10: each window sums to 20 (verified on
    // hardware through the LLVM x Cranelift differential, test_sse41).
    let a = _mm_set1_epi8(5);
    let b = _mm_set1_epi8(10);
    let r = _mm_mpsadbw_epu8::<0>(a, b);
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v, [20; 8], "mpsadbw constant 5 vs 10");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn check_minpos() {
    // lanes [10, 5, 8, 2, 7, 1, 9, 3]: minimum 1 at index 5.
    let h = _mm_set_epi16(3, 9, 1, 7, 2, 8, 5, 10);
    let r = _mm_minpos_epu16(h);
    let mut v = [0i16; 8];
    _mm_storeu_si128(v.as_mut_ptr() as *mut _, r);
    assert_eq!(v[0], 1, "minpos value");
    assert_eq!(v[1], 5, "minpos index");
    assert_eq!(&v[2..], &[0, 0, 0, 0, 0, 0], "minpos upper words zeroed");
}

#[cfg(target_arch = "x86_64")]
fn main() {
    unsafe {
        if is_x86_feature_detected!("sse4.1") {
            check_dot_products();
            check_insertps();
            check_mpsadbw();
            check_minpos();
        }
    }
    println!("sse41 ok");
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("sse41 ok (skipped: not x86_64)");
}
