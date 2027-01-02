//@ only-aarch64
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![allow(internal_features)]
#![feature(rustc_attrs)]

#[rustc_scalable_vector(4)]
pub struct ScalableSimdFloat(f32);

unsafe fn test<T>(f: T)
where
    T: Fn(ScalableSimdFloat), //~ ERROR: scalable vectors cannot be tuple fields
{
}

fn main() {}
