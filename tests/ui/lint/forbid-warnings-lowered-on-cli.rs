//! A later flag that lowers a lint forbidden through `-F warnings` on the command line.
//! The `forbidden_lint_lowered_on_cli` warning stays a warning under `-F warnings`.
//@ revisions: allow force-warn
//@ no-preset-lint-levels
//@[allow] compile-flags: -F warnings -A unused_variables
//@[allow] check-pass
//@[force-warn] compile-flags: -F warnings --force-warn unused_variables
//@[force-warn] check-pass

#![crate_type = "lib"]

//~? WARN incompatible with previous forbid
//~? WARN this was previously accepted

pub fn f() {
    let x = 1;
    //[force-warn]~^ WARN unused variable: `x`
}
