// Check that (direct) type-level const paths correctly induce trait object lifetime defaults.
// issue: <https://github.com/rust-lang/rust/issues/151649>
//
//@ check-pass
#![feature(gca_min_const_items)]
#![feature(generic_const_items)] // only used in *some* test cases

mod self_ty_param {
    trait Outer<'a>: 'a { #[rustc_always_gca] const K: usize; }

    impl<'a> Outer<'a> for dyn super::Inner + 'a {
        const K: usize = std::gca!(0);
    }

    fn f<'r>(x: [(); std::gca!(<dyn super::Inner + 'r as Outer<'r>>::K)]) { /*check*/ g(x); }
    // We deduce `dyn Inner + 'r` from bound `'a` on self ty param of trait `Outer`.
    fn g<'r>(_: [(); std::gca!(<dyn super::Inner as Outer<'r>>::K)]) {}
}

mod trait_ref_in_qpath {
    trait Outer<'a, T: 'a + ?Sized> { #[rustc_always_gca] const K: usize; }

    fn f<'r, T: Outer<'r, dyn super::Inner + 'r>>(
        x: [(); std::gca!(<T as Outer<'r, dyn super::Inner + 'r>>::K)]
    ) { /*check*/ g::<T>(x) }
    // We deduce `dyn Inner + 'r` from bound `'a` on ty param `T` of trait `Outer`.
    fn g<'r, T: Outer<'r, dyn super::Inner + 'r>>(
        _: [(); std::gca!(<T as Outer<'r, dyn super::Inner>>::K)]
    ) {}
}

mod own {
    trait Outer { #[rustc_always_gca] const K<'a, T: 'a + ?Sized>: usize; }

    fn f<'r, T: Outer>(x: [(); std::gca!(<T as Outer>::K::<'r, dyn super::Inner + 'r>)]) {
        /*check*/g::<T>(x)
    }
    // We deduce `dyn Inner + 'r` from bound `'a` on ty param `T` of assoc const `K`.
    fn g<'r, T: Outer>(_: [(); std::gca!(<T as Outer>::K::<'r, dyn super::Inner>)]) {}
}

mod parent {
    trait Outer<'a> { #[rustc_always_gca] const K<T: 'a + ?Sized>: usize; }

    fn f<'r, T: Outer<'r>>(x: [(); std::gca!(<T as Outer<'r>>::K::<dyn super::Inner + 'r>)]) {
        /*check*/ g::<T>(x)
    }
    // We deduce `dyn Inner + 'r` from bound `'a` on ty param `T` of assoc const `K`.
    fn g<'r, T: Outer<'r>>(_: [(); std::gca!(<T as Outer<'r>>::K::<dyn super::Inner>)]) {}
}

mod free {
    const K<'a, T: 'a + super::AbideBy<'a> + ?Sized>: usize = std::gca!(0);

    // We deduce `dyn Inner + 'r` from bound `'a` on ty param `T` of free const `K`.
    struct X<'r>([(); std::gca!(K::<'r, dyn super::Inner>)]);
}

trait Inner {}

// We use this to test that a given trait object lifetime bound is
// *exactly equal* to a given lifetime (not longer, not shorter).
trait AbideBy<'a> {}
impl<'a> AbideBy<'a> for dyn Inner + 'a {}

fn main() {}
