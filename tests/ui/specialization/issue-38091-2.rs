//@ revisions: old next
//[old]~^ ERROR overflow evaluating the requirement `i32: Check`
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[old] build-fail
//@[next] check-fail

#![feature(specialization)]

trait Iterate<'a> {
    type Ty: Valid;
    fn iterate(self);
}
impl<'a, T> Iterate<'a> for T
where
    T: Check,
{
    default type Ty = ();
    default fn iterate(self) {}
}

trait Check {}
impl<'a, T> Check for T where <T as Iterate<'a>>::Ty: Valid {}
//[next]~^ ERROR overflow evaluating the requirement

trait Valid {}

impl Valid for () {}

fn main() {
    Iterate::iterate(0);
    //[next]~^ ERROR overflow evaluating the requirement
}
