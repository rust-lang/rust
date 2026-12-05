//@ revisions: no unspecified thin fat
//@ needs-tpde
//@ ignore-parallel-frontend changes diagnostics
//@ compile-flags: -Zllvm-tpde
//
//@[no] build-pass
//@[unspecified] build-pass
//@[thin] check-fail
//@[fat] check-fail
//
//@[no] compile-flags: -Clto=no
//@[thin] compile-flags: -Clto=thin
//@[fat] compile-flags: -Clto=fat

//~? WARN: using -Zllvm-tpde without the parallel frontend will have little effect on compile times
//~? NOTE: try passing --jobs-frontend=<N> to rustc

//[thin,fat]~? ERROR: using -Zllvm-tpde with LTO enabled is not supported

fn main() {}
