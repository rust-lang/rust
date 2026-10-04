//@ check-fail
//@ compile-flags: -Zquery-dep-graph --cfg active --check-cfg=cfg(active,inactive)

#![feature(rustc_attrs)]
#![crate_type = "rlib"]
#![rustc_expected_metadata_state(cfg = "active", state = "discarded")]
//~^ ERROR attribute requires `-C incremental`
#![rustc_expected_metadata_state(cfg = "inactive", state = "discarded")]

#[rustc_clean(cfg = "active")] //~ ERROR attribute requires `-C incremental`
pub fn active() {}

#[rustc_clean(cfg = "inactive")]
pub fn inactive() {}
