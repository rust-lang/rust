//@ run-pass
//@ aux-build:main_functions.rs

extern crate main_functions;
pub use main_functions::with_track_caller as main;
