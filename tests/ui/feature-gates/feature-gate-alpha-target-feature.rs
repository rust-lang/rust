//@ only-alpha
#![no_std]
#![crate_type = "lib"]

#[target_feature(enable = "ev6")]
//~^ ERROR the target feature `ev6` is currently unstable
pub unsafe fn ev6() {}
