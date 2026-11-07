//@ revisions: old next
//@[old] run-pass
//@[old] only-linux
//@[next] build-fail
//@[next] failure-status: 101
//@[next] dont-check-compiler-stderr
//@[next] known-bug: #57893
//@[next] known-bug: #166055
//@[next] compile-flags: -Znext-solver
//@ compile-flags: -Clto -Zsanitizer=cfi -Cunsafe-allow-abi-mismatch=sanitizer -Ccodegen-units=1 -Ctarget-feature=-crt-static
//@ no-prefer-dynamic
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ needs-sanitizer-cfi
//@ ignore-backends: gcc
#![feature(forget_trait)]
use std::hint::black_box;

trait Helper { type This: ?Sized; }
impl<T: ?Sized> Helper for T { type This = T; }

trait Super { type Out; }
trait Sub: Super {
    fn impl_method(&mut self) -> Self::Out;
}

/// This impl causes ambiguity when normalizing `<dyn Sub<Out = u32> as Super>::Out` because it
/// overlaps the built-in supertrait bound on `dyn Sub<Out = u32>: Super`.
///
/// We must still transform the instance in this case, because `Sub` is in fact callable;
/// otherwise the calls below will trap.
///
/// We remove forget because cfi doesn't properly consider it.
impl Super for <(dyn Sub<Out = u32> + ?std::marker::Forget) as Helper>::This {
    // Note the conflicting type.
    type Out = i32;
}

struct S;
impl Super for S { type Out = u32; }
impl Sub for S {
    #[inline(never)]
    fn impl_method(&mut self) -> u32 { 10 }
}

fn main() {
    let mut s = S;
    let d: &mut (dyn Sub<Out = u32> + Send) = black_box(&mut s);
    assert_eq!(d.impl_method(), 10);
}
