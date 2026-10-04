//@ check-fail
//@ compile-flags: -Zquery-dep-graph --check-cfg=cfg(rpass1)
//@ normalize-stderr: "and \d+ more" -> "and X more"

#![feature(rustc_attrs)]
#![crate_type = "rlib"]
#![deny(unexpected_cfgs)]
#![rustc_expected_metadata_state(cfg = "rpas1", state = "discarded")]
//~^ ERROR unexpected `cfg` condition name: `rpas1`

#[rustc_clean(cfg = "rpass_1")] //~ ERROR unexpected `cfg` condition name: `rpass_1`
pub fn misspelled() {}

#[rustc_clean(cfg = "rpass1")]
pub fn spelled() {}
