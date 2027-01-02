//@ compile-flags: -Zno-profiler-runtime
//@ compile-flags: -Cinstrument-coverage -Copt-level=0

#![crate_type = "lib"]

// Every used coverage record carries a function hash in the third field.
// The hash must fit in 60 bits: LLVM reserves the top 4 bits for flags.
// The pattern below matches exactly the decimal integers in [0, 2^60);
// it is a digit trie for 2^60 - 1 = 1152921504606846975, so do not
// hand-edit it. A simpler digit-count bound would wrongly accept
// hashes in [2^60, 2^63) and negative encodings of hashes >= 2^63.
// CHECK-COUNT-64: @__covrec_{{[A-F0-9]+}}u = {{.*}} <{ i64 {{-?[0-9]+}}, i32 {{[0-9]+}}, i64 {{(0|[1-9][0-9]{0,17}|10[0-9]{17}|11[0-4][0-9]{16}|115[01][0-9]{15}|1152[0-8][0-9]{14}|11529[01][0-9]{13}|1152920[0-9]{12}|1152921[0-4][0-9]{11}|115292150[0-3][0-9]{9}|1152921504[0-5][0-9]{8}|115292150460[0-5][0-9]{6}|1152921504606[0-7][0-9]{5}|11529215046068[0-3][0-9]{4}|115292150460684[0-5][0-9]{3}|1152921504606846[0-8][0-9]{2}|11529215046068469[0-6][0-9]|115292150460684697[0-4]|1152921504606846975)}}, i64

pub fn f0() {}
pub fn f1() {}
pub fn f2() {}
pub fn f3() {}
pub fn f4() {}
pub fn f5() {}
pub fn f6() {}
pub fn f7() {}
pub fn f8() {}
pub fn f9() {}
pub fn f10() {}
pub fn f11() {}
pub fn f12() {}
pub fn f13() {}
pub fn f14() {}
pub fn f15() {}
pub fn f16() {}
pub fn f17() {}
pub fn f18() {}
pub fn f19() {}
pub fn f20() {}
pub fn f21() {}
pub fn f22() {}
pub fn f23() {}
pub fn f24() {}
pub fn f25() {}
pub fn f26() {}
pub fn f27() {}
pub fn f28() {}
pub fn f29() {}
pub fn f30() {}
pub fn f31() {}
pub fn f32() {}
pub fn f33() {}
pub fn f34() {}
pub fn f35() {}
pub fn f36() {}
pub fn f37() {}
pub fn f38() {}
pub fn f39() {}
pub fn f40() {}
pub fn f41() {}
pub fn f42() {}
pub fn f43() {}
pub fn f44() {}
pub fn f45() {}
pub fn f46() {}
pub fn f47() {}
pub fn f48() {}
pub fn f49() {}
pub fn f50() {}
pub fn f51() {}
pub fn f52() {}
pub fn f53() {}
pub fn f54() {}
pub fn f55() {}
pub fn f56() {}
pub fn f57() {}
pub fn f58() {}
pub fn f59() {}
pub fn f60() {}
pub fn f61() {}
pub fn f62() {}
pub fn f63() {}
