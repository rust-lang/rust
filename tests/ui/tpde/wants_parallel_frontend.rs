//@ revisions: serial parallel
//@ needs-tpde
//@ ignore-parallel-frontend changes diagnostics
//@ compile-flags: -Zllvm-tpde -Zunstable-options
//@ build-pass
//
//@[serial] compile-flags: --jobs-frontend=1
//@[parallel] compile-flags: --jobs-frontend=2

//[serial]~? WARN: using -Zllvm-tpde without the parallel frontend will have little effect on compile times
//[serial]~? NOTE: try passing --jobs-frontend=<N> to rustc

fn main() {}
