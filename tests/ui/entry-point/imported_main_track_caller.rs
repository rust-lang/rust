//@ run-pass

#[track_caller]
fn with_track_caller() {}

use with_track_caller as main;
