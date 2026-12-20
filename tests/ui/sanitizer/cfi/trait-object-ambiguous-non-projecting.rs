//@ run-pass
//@ only-linux
//@ compile-flags: -Clto -Zsanitizer=cfi -Cunsafe-allow-abi-mismatch=sanitizer -Ccodegen-units=1 -Ctarget-feature=-crt-static -Znext-solver
//@ no-prefer-dynamic
//@ ignore-compare-mode-next-solver (always -Znext-solver)
//@ needs-sanitizer-cfi
//@ ignore-backends: gcc

use std::hint::black_box;

trait Helper { type This: ?Sized; }
impl<T: ?Sized> Helper for T { type This = T; }

trait Super { type Out; }

// In the new solver the where clause forces `impossible_clauses` to normalize `<dyn Sub<Out = u32>
// as Super>::Out`, where `unsound_prefer_builtin_dyn_impl` does not apply. That normalization leads
// to the ambiguity described below.
//
// The clause causes a cycle error in the old solver, which is why we only build this test for the
// new solver.
trait Sub: Super where Self::Out: Copy {
    fn impl_method(&mut self) -> u32;
    #[inline(never)]
    fn provided_method(&mut self) -> u32 { 20 }
}

/// This impl causes ambiguity when checking clauses for `dyn Sub<Out = u32>: Sub` because it
/// overlaps the built-in supertrait bound on `dyn Sub<Out = u32>: Super`.
///
/// We must still transform the instance in this case, because `Sub` is in fact callable;
/// otherwise the calls below will trap.
impl Super for <dyn Sub<Out = u32> as Helper>::This {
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
    assert_eq!(d.provided_method(), 20);
}
