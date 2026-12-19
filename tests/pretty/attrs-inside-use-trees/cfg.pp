#![feature(prelude_import)]
#![no_std]
//@ pretty-mode:expanded
//@ pretty-compare-only
//@ pp-exact:cfg.pp
#![feature(attrs_in_use_trees)]
extern crate std;
#[prelude_import]
use ::std::prelude::rust_2015::*;
#[allow(unused)]
use std::{ fmt, sync::{}};
