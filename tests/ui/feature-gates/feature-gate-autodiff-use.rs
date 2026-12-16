//@ revisions: nightly stable
//@[nightly] only-nightly
//@[stable] act-as-stable

// This checks that without enabling the autodiff feature, we can't import std::autodiff::autodiff;

#![crate_type = "lib"]

use std::autodiff::autodiff_reverse;
//~^ ERROR use of unstable library feature `autodiff`
//~| NOTE marked as unstable here
//~| NOTE see issue #124509 <https://github.com/rust-lang/rust/issues/124509> for more information
//[nightly]~^^^^ HELP add `#![feature(autodiff)]` to the crate attributes to enable
//[nightly]~| NOTE this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date

#[autodiff_reverse(dfoo)]
//~^ ERROR use of unstable library feature `autodiff` [E0658]
//~| NOTE marked as unstable here
//~| NOTE see issue #124509 <https://github.com/rust-lang/rust/issues/124509> for more information
//[nightly]~^^^^ HELP add `#![feature(autodiff)]` to the crate attributes to enable
//[nightly]~| NOTE this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date

fn foo() {}
