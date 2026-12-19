// Lints should work properly inside use trees.

#![feature(attrs_in_use_trees)]
use std::{#[allow(unused_imports)]io,#[deny(unused_imports)]fmt};
//~^ ERROR unused import: `fmt`
fn main(){}
