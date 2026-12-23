//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass

#![feature(const_trait_impl)]

const trait Trait {
    type Assoc: [const] Trait;
    fn func() -> i32;
}

const fn unqualified<T: [const] Trait>() -> i32 {
    T::Assoc::func()
}

const fn qualified<T: [const] Trait>() -> i32 {
    <T as Trait>::Assoc::func()
}

fn main() {}
