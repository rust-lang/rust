//@ check-fail
//@ compile-flags: -Zquery-dep-graph
//@ compile-flags: --check-cfg=cfg(only_values,values("known_value")) --check-cfg=cfg(never,values())
//@ normalize-stderr: "and \d+ more" -> "and X more"

#![feature(rustc_attrs)]
#![crate_type = "rlib"]
#![deny(unexpected_cfgs)]
#![rustc_expected_metadata_state(cfg = "known_value", state = "discarded")]
//~^ ERROR unexpected `cfg` condition name: `known_value`

#[rustc_clean(cfg = "known_value")] //~ ERROR unexpected `cfg` condition name: `known_value`
pub fn name_is_a_value() {}

#[rustc_clean(cfg = "TRUE")] //~ ERROR unexpected `cfg` condition name: `TRUE`
pub fn name_is_a_boolean() {}

#[rustc_clean(cfg = "only_value")] //~ ERROR unexpected `cfg` condition name: `only_value`
pub fn similar_name_needs_a_value() {}

#[rustc_clean(cfg = "only_values")] //~ ERROR unexpected `cfg` condition value: (none)
pub fn name_needs_a_value() {}

#[rustc_clean(cfg = "never")] //~ ERROR unexpected `cfg` condition value: (none)
pub fn name_has_no_values() {}

#[rustc_clean(cfg = r"only_value")] //~ ERROR unexpected `cfg` condition name: `only_value`
pub fn raw_string() {}

#[rustc_clean(cfg = r#"only_value"#)] //~ ERROR unexpected `cfg` condition name: `only_value`
pub fn raw_string_with_hash() {}

macro_rules! assert_clean {
    ($cfg:literal) => {
        #[rustc_clean(cfg = $cfg)] //~ ERROR unexpected `cfg` condition name: `only_value`
        pub fn from_macro() {}
    };
}
assert_clean!("only_value");

#[rustc_clean(cfg = "two words")] //~ ERROR unexpected `cfg` condition name: `two words`
pub fn name_with_a_space() {}

#[rustc_clean(cfg = "1")] //~ ERROR unexpected `cfg` condition name: `1`
pub fn name_is_a_number() {}

#[rustc_clean(cfg = "")]
pub fn empty_name() {}
