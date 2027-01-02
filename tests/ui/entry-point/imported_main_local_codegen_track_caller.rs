//@ run-pass
//@ aux-build:main_functions.rs

extern crate main_functions;
pub use main_functions::local_codegen_track_caller as main;
