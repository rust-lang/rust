//@ revisions: off unspecified packed unpacked
//@ needs-tpde
//@ ignore-parallel-frontend changes diagnostics
//@ compile-flags: -Zllvm-tpde
//
//@[off] build-pass
//@[unspecified] build-pass
//@[packed] check-fail
//@[unpacked] check-fail
//
//@[off] compile-flags: -Csplit-debuginfo=off
//@[packed] compile-flags: -Csplit-debuginfo=packed
//@[unpacked] compile-flags: -Csplit-debuginfo=unpacked

//~? WARN: using -Zllvm-tpde without the parallel frontend will have little effect on compile times
//~? NOTE: try passing --jobs-frontend=<N> to rustc

//[packed,unpacked]~? ERROR: using -Zllvm-tpde with split debuginfo is not supported

fn main() {}
