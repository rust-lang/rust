//@ pretty-mode:expanded
//@ pretty-compare-only
//@ pp-exact:cfg.pp

#[allow(unused)]
use std::{#[cfg(false)]io,#[cfg(true)]fmt,sync::{#[cfg(true)]#[cfg(false)]Arc}};
