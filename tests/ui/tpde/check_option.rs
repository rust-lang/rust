//@ revisions: implicit try only invalid
//@ needs-tpde
//@ ignore-parallel-frontend changes diagnostics
//
//@[implicit] build-pass
//@[try] build-pass
//@[only] build-pass
//@[invalid] check-fail
//
//@[implicit] compile-flags: -Zllvm-tpde
//@[try] compile-flags: -Zllvm-tpde=try
//@[only] compile-flags: -Zllvm-tpde=only
//@[invalid] compile-flags: -Zllvm-tpde=invalid

//[implicit,try,only]~? WARN: using -Zllvm-tpde without the parallel frontend will have little effect on compile times
//[implicit,try,only]~? NOTE: try passing --jobs-frontend=<N> to rustc

//[invalid]~? ERROR: incorrect value `invalid` for unstable option `llvm-tpde` - either no value or one of: `try` (default), `only` was expected

fn main() {}
