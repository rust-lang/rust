//! Regression test for <https://github.com/rust-lang/rust/issues/108361>.
//! A type alias impl trait defined as a closure that returns itself
//! used to hang the compiler. It should error with an overflow instead.

#![feature(type_alias_impl_trait)]

type Recur = impl FnOnce() -> Recur;

#[define_opaque(Recur)]
fn recur_def() -> Recur {
    //~^ ERROR overflow evaluating the requirement
    || recur_def()
}

fn main() {}
