// Forbid invalid attributes inside use trees.
#![feature(attrs_in_use_trees)]
use std::{
    #[derive(Debug)]io,#[derive(aaa)]fs,
    //~^ ERROR expected non-macro
    //~| ERROR expected non-macro
    #[cfg(true)]collections::{#[inline]HashMap,#[cold]HashSet}
    //~^ ERROR `inline` attribute cannot be used on use statements
    //~| WARN `cold` attribute cannot be used on use statements
    //~| WARN  this was previously accepted by the compiler but is being phased out
};

fn main(){}
