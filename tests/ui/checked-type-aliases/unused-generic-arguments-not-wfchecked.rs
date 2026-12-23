// We currently fail to wfcheck generic arguments that correspond to unused CTA generic parameters
// since we generally normalize types before wfchecking them, so we accidentally "expand them away"
// before we can check them.
//
// (We do still check predicates that reference unused parameters, of course.)
//
// FIXME(checked_type_aliases): I consider #100041 to be a stabilization-blocking concern for CTA!
// The *entire premise* of CTA is wfchecking; we can't have such obvious holes in it!
// For a hypothetical `retained_type_aliases` this would not matter, of course.
//
//@ revisions: current-bugged next-bugged next-fixed
//
//@[current-bugged] compile-flags: -Znext-solver=coherence
//@[next-bugged] compile-flags: -Znext-solver
//@[next-fixed] compile-flags: -Znext-solver
//@ ignore-compare-mode-next-solver (explicit revisions)
//
//@[current-bugged] known-bug: #100041
//@[current-bugged] check-pass
//@[next-bugged] known-bug: #100041
//@[next-bugged] check-pass

#![feature(checked_type_aliases)]

type A<T: ?Sized> = ();

type A0 = A<[str]>; // FIXME: `str: Sized` unsatisfied
type A1<'r> = A<&'static &'r ()>; // FIXME: `'r: 'static` unsatisfied
#[cfg(not(next_bugged))] type A2 = A<[(); panic!()]>; // FIXME: `panic!()` diverging
//[next-fixed]~^ ERROR evaluation panicked

#[cfg(not(next_bugged))] const _: A<[str]> = (); // FIXME: `str: Sized` unsatisfied

fn main() {}
