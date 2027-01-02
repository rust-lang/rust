#![feature(staged_api)]
#![stable(feature = "rust1", since = "1.0.0")]

#[unstable(feature = "internal_ok", issue = "none", internal)]
pub fn foo_no_issue() {}

#[unstable(feature = "internal_with_issue", issue = "12345", internal)]
pub fn foo_with_issue() {}

#[unstable(feature = "dup_internal", issue = "none", internal, internal)]
//~^ ERROR malformed `unstable` attribute input [E0538]
fn wrong_dup_internal() {}

#[unstable(feature = "bad_internal_arg", issue = "none", internal = "yes")]
//~^ ERROR malformed `unstable` attribute input
fn wrong_internal_arg() {}

#[stable(feature = "stable_internal", since = "1.0.0", internal)]
//~^ ERROR malformed `stable` attribute input
fn wrong_stable_with_internal() {}

#[rustc_const_stable(feature = "const_stable_internal", since = "1.0.0", internal)]
//~^ ERROR malformed `rustc_const_stable` attribute input
const fn wrong_const_stable_with_internal() {}

#[unstable(feature = "mismatch_internal", issue = "none", internal)]
fn wrong_mismatch_first() {}

#[unstable(feature = "mismatch_internal", issue = "none")]
//~^ ERROR feature `mismatch_internal` is declared non-internal, but was previously declared internal
fn wrong_mismatch_second() {}

#[unstable(feature = "internal_without_issue", internal)]
fn internal_without_issue() {}

fn main() {}
