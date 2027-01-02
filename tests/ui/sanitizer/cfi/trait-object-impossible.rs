//@ build-pass
//@ compile-flags: --crate-type=rlib -Cunsafe-allow-abi-mismatch=sanitizer -Ctarget-feature=-crt-static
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

pub trait Context {
    type Returns: Assoc<Owner = Self> + Default;
    fn produce(&mut self) -> Self::Returns;

    #[inline(never)]
    fn provided(&mut self) -> Self::Returns { Self::Returns::default() }

    fn consume(self) -> Self::Returns;
}

pub struct Ctx;

/// This impl's trait object is constructible, but not callable (in other words the trait object
/// does not actually implement `Context`): `dyn Context<Returns = Iter>` violates the `Assoc<Owner
/// = Self>` bound on `Context::Returns`. `Self` is now the `dyn Context`, and `Iter` only
/// implements `Assoc<Owner = Ctx>`.
///
/// The test triggers CFI instance transforms of methods and vtable shims, which caused an ICE in
/// #166055.
impl Context for Ctx {
    type Returns = Iter;

    #[inline(never)]
    #[track_caller] // trigger ShimKind::Reify with the unsizing coercion below
    fn produce(&mut self) -> Iter {
        Iter
    }

    #[inline(never)]
    fn consume(self) -> Self::Returns {
        Iter
    }
}

pub trait Assoc {
    type Owner;
}

#[derive(Default)]
pub struct Iter;

impl Assoc for Iter {
    type Owner = Ctx;
}

/// Force the trait object to be constructed.
#[inline(never)]
pub fn unsize(c: &mut Ctx) -> &mut dyn Context<Returns = Iter> { c }
