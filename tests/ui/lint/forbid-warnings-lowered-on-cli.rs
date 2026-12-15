//! A later flag that lowers a lint forbidden through `-F warnings` on the command line.
//@ revisions: allow force-warn
//@ no-preset-lint-levels
//@[allow] compile-flags: -F warnings -A unused_variables
//@[allow] check-pass
//@[force-warn] compile-flags: -F warnings --force-warn unused_variables
//@[force-warn] check-pass

#![crate_type = "lib"]

pub fn f() {
    let x = 1;
    //[force-warn]~^ WARN unused variable: `x`
}
