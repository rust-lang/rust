//@ revisions: bfail1 bpass2 bfail3 bfail4
//@ compile-flags: -Zquery-dep-graph

#![feature(rustc_attrs)]
#![allow(internal_features)]
#![crate_type = "rlib"]
#![rustc_expected_metadata_state(cfg = "bfail1", state = "reused")]
//[bfail1]~^ ERROR there is no previous session to compare with
#![rustc_expected_metadata_state(cfg = "bfail1", state = "changed")]
//[bfail1]~^ ERROR there is no previous session to compare with
#![rustc_expected_metadata_state(cfg = "bfail1", state = "discarded")]
//[bfail1]~^ ERROR there is no previous session to compare with
#![rustc_expected_metadata_state(cfg = "bfail3", state = "changed")]
//[bfail3]~^ ERROR expected metadata hash to be changed, but it was reused
//[bfail3]~| ERROR expected metadata to be rebuilt, but it was reused
#![rustc_expected_metadata_state(cfg = "bfail3", state = "discarded")]
//[bfail3]~^ ERROR expected the previous session to be discarded, but it was loaded
#![rustc_expected_metadata_state(cfg = "bfail4", state = "reused")]
//[bfail4]~^ ERROR expected metadata hash to be reused, but it was changed
//[bfail4]~| ERROR expected metadata to be reused, but it was rebuilt

#[cfg(not(bfail4))]
pub fn value() -> u32 {
    1
}

#[cfg(bfail4)]
pub fn value() -> u32 {
    2
}
