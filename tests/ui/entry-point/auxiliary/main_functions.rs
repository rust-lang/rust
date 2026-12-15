// FIXME(#167012): Coercing a `#[track_caller]` fn downstream is broken with `-Cprefer-dynamic`
#![crate_type = "lib"]
//@ no-prefer-dynamic

pub fn boilerplate() {}

#[inline]
pub fn local_codegen() {}

#[track_caller]
pub fn with_track_caller() {}

#[inline]
#[track_caller]
pub fn local_codegen_track_caller() {}
