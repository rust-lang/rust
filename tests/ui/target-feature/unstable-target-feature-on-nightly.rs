//! Ensure that on nightly we don't warn about using unstable target features.

//@ only-x86_64

//@ compile-flags: -Ctarget-feature=+x87 --crate-type=rlib
//@ check-pass
//@ revisions: stable nightly_without nightly_with
//@[stable] act-as-stable
//@[nightly_without] only-nightly
//@[nightly_with] only-nightly
//@[nightly_with] compile-flags: -Zunstable-target-features

//[stable,nightly_without]~? WARNING unstable feature specified for `-Ctarget-feature`: `x87`
