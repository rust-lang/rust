//@ revisions: unoptimized optimized ub
//@ known-bug: #161405
//@[unoptimized] run-pass
//@[optimized] run-pass
//@[ub] build-pass
//@ compile-flags: -Znext-solver=globally -Copt-level=0
//@[unoptimized] compile-flags: -Zmir-opt-level=0
//@[optimized] compile-flags: -Zmir-opt-level=4
//@[ub] compile-flags: -Copt-level=3

// A GAT's item bound cannot prove a specialization guard unless the GAT's own
// where-clause holds. Generic proof and concrete dispatch must agree after
// substitution and at every MIR optimization level. Known bug #161405 violates
// this for a higher-ranked projection unavailable on an unsized type: the run-pass
// revisions select different bodies, and the build-only ub revision routes the
// invalid proof through a dyn call to LLVM unreachable. A fix must reject the
// proof or consistently select the parent.

#![feature(lifetime_dependent_specialization)]
#![allow(incomplete_features)]
#![forbid(unsafe_code)]

// The declared Copy bound is usable generically even when the GAT is unavailable.
trait Family { type Item<'a>: Copy where Self: Sized; }
impl Family for str {}
impl Family for u8 { type Item<'a> = u8; }

#[cfg(ub)]
trait Operation<T: Family + ?Sized> {
    fn run(&self) -> u8 where for<'a> T::Item<'a>: Copy { 1 }
}
#[cfg(ub)]
impl<T: Family + ?Sized> Operation<T> for () {}
#[cfg(ub)]
#[inline(never)]
fn invoke<T: Family + ?Sized>(op: &dyn Operation<T>) -> u8 { op.run() }

trait Guard { fn value() -> u8; }
impl<T: Family + ?Sized> Guard for Box<T> where for<'a> T::Item<'a>: Copy {
    fn value() -> u8 {
        #[cfg(ub)]
        { invoke::<T>(&()) }
        #[cfg(not(ub))]
        { 1 }
    }
}

trait Dispatch: Sized { fn branch(&self) -> u8; }
impl<T: ?Sized> Dispatch for Box<T> { default fn branch(&self) -> u8 { 0 } }
impl<T: ?Sized> Dispatch for Box<T> where Box<T>: Guard {
    fn branch(&self) -> u8 { Self::value() }
}
fn branch<T: Family + ?Sized>(value: Box<T>) -> u8 { value.branch() }

fn main() {
    // FIXME(#161405): str should be rejected or select the parent at every opt level.
    // The run-pass revisions record the current branch difference without invoking UB.
    // The build-only `ub` revision reaches a missing dyn-method slot and traps.
    assert_eq!(branch::<str>("text".into()), u8::from(cfg!(optimized)));
    #[cfg(not(ub))]
    assert_eq!(branch(Box::new(1u8)), 1);
}
