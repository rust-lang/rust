//@ run-pass
//@ only-linux
//@ compile-flags: -Cunsafe-allow-abi-mismatch=sanitizer -Ctarget-feature=-crt-static
//@ no-prefer-dynamic
//@ revisions: old-cfi next-cfi old-kcfi next-kcfi
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old-cfi] compile-flags: -Znext-solver=coherence -Zsanitizer=cfi -Clto -Ccodegen-units=1
//@[next-cfi] compile-flags: -Znext-solver -Zsanitizer=cfi -Clto -Ccodegen-units=1
//@[old-kcfi] compile-flags: -Znext-solver=coherence -Zsanitizer=kcfi -Cpanic=abort
//@[next-kcfi] compile-flags: -Znext-solver -Zsanitizer=kcfi -Cpanic=abort
//@[old-cfi] needs-sanitizer-cfi
//@[next-cfi] needs-sanitizer-cfi
//@[old-kcfi] needs-sanitizer-kcfi
//@[next-kcfi] needs-sanitizer-kcfi
//@ ignore-backends: gcc

use std::hint::black_box;

trait Valid: 'static + Send {
    type Assoc: Bound<'static>;
    fn impl_method(&self) -> u32;
    #[inline(never)]
    fn provided_method(&self) -> u32 { 2 }
}

struct S;

/// Unlike in `trait-object-impossible.rs`, this impl is dyn-callable. Check that we correctly
/// transform method instances for CFI.
///
/// The 'static + Send bounds are there to guard against edge cases that might arise from (1) erased
/// lifetimes and (2) stripping of auto traits from trait object types (i.e. we still see that `dyn
/// Valid<Assoc = ...>` is callable, without a `+ Send` bound).
impl Valid for S {
    type Assoc = u32;
    #[inline(never)]
    fn impl_method(&self) -> u32 { 1 }
}

trait Bound<'a> {}
impl Bound<'static> for u32 {}

fn main() {
    let d: &dyn Valid<Assoc = u32> = black_box(&S);
    assert_eq!(d.impl_method(), 1);
    assert_eq!(d.provided_method(), 2);

    let f: Box<dyn FnOnce() -> u32> = black_box(Box::new(|| 3));
    assert_eq!(f(), 3);
}
