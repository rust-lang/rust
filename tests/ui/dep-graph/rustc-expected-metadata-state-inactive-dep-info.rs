//@ build-pass
//@ incremental
//@ compile-flags: -Zquery-dep-graph --crate-type=rlib --emit=dep-info
//@ compile-flags: --check-cfg=cfg(inactive)

#![feature(rustc_attrs)]
#![rustc_expected_metadata_state(cfg = "inactive", state = "reused")]
