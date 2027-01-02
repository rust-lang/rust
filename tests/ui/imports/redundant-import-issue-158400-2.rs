#![feature(rustc_private)]
#![deny(redundant_imports)]
//~^ NOTE the lint level is defined here

extern crate cfg_if;

cfg_if::cfg_if! {
    if #[cfg(true)] {
        #[path = "auxiliary/aux-issue-158400.rs"]
        pub mod foo; //~? ERROR the item `None` is imported redundantly
    }
}

#[allow(unused)]
fn main() {}
