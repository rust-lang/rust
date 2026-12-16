//! Regression test for <https://github.com/rust-lang/rust/issues/126296>.
//!
//! These recursive impls previously caused an E0275 overflow during overlap checking.
//! This was fixed by stabilizing `-Znext-solver=coherence` in #130654.

//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

mod const_generic_borrow {
    use std::borrow::Borrow;

    trait A {
        const XXX: usize = 1;
    }

    struct Special<U>(U);
    struct Wrapper<T, const N: usize>([T; N]);

    impl<T, const N: usize> A for Special<Wrapper<T, N>>
    where
        Special<T>: A,
    {
    }

    impl<T: Borrow<str>> A for Special<T> {}

    pub(super) fn check() {
        let _ = <Special<Wrapper<String, 1>> as A>::XXX;
    }
}

mod self_contained {
    struct Thing;
    trait IsThing {}
    impl IsThing for Thing {}

    trait A {}

    struct Special<U>(U);
    struct Wrapper<T>(T);

    impl<T> A for Special<Wrapper<T>>
    where
        Special<T>: A,
    {
    }

    impl<T: IsThing> A for Special<T> {}

    fn require_a<T: A>() {}

    pub(super) fn check() {
        require_a::<Special<Wrapper<Thing>>>();
    }
}

mod unimplemented_trait {
    trait Unimplemented {}

    struct Special<U>(U);
    struct Wrapper<T>(T);

    trait A {}

    impl<T> A for Special<Wrapper<T>>
    where
        Special<T>: A,
    {
    }

    impl<T: Unimplemented> A for Special<T> {}
}

fn main() {
    const_generic_borrow::check();
    self_contained::check();
}
