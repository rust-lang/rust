// gate-test-rustc_private
//@ normalize-stderr: " --> .*index.crates.io-.*/cfg-if-.*/src/lib.rs:1:0" -> " --> index.crates.io-XXX/cfg-if/src/lib.rs:1:0"

extern crate cfg_if; //~ ERROR  use of unstable library feature `rustc_private`

fn main() {}
