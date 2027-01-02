//@ check-pass
//@ revisions: next old
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
#![feature(const_trait_impl)]

const trait Tr {
    fn a(self) -> i32;
}

const impl Tr for () {
    fn a(self) -> i32 {
        42
    }
}

const fn need_const_closure<T: [const] FnOnce(()) -> i32>(x: T) -> i32 {
    x(())
}

const _: () = assert!(need_const_closure(Tr::a) == 42);

fn main() {}
