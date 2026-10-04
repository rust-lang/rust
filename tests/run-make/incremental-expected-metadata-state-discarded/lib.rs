#![feature(rustc_attrs)]
#![allow(internal_features)]
#![rustc_expected_metadata_state(cfg = "expect_reused", state = "reused")]
#![rustc_expected_metadata_state(cfg = "expect_changed", state = "changed")]
#![rustc_expected_metadata_state(cfg = "expect_discarded", state = "discarded")]

pub fn value() -> u32 {
    1
}
