//! Ensure that "forbid" always trumps" allow" in CLI arguments, no matter the order
//! and no matter whether it is used with a lint group vs an individual lint.
// ignore-tidy-linelength
//@ revisions: forbid-first-group allow-first-group forbid-first-lint allow-first-lint forbid-first-mix1 allow-first-mix1 forbid-first-mix2 allow-first-mix2
//@ revisions: forbid-deny forbid-force-warn cap-lints-warn
//@[forbid-first-group] compile-flags: -F unused -A unused
//@[allow-first-group] compile-flags: -A unused -F unused
//@[forbid-first-lint] compile-flags: -F unused_variables -A unused_variables
//@[allow-first-lint] compile-flags: -A unused_variables -F unused_variables
//@[forbid-first-mix1] compile-flags: -F unused -A unused_variables
//@[allow-first-mix1] compile-flags: -A unused_variables -F unused
//@[forbid-first-mix2] compile-flags: -F unused_variables -A unused
//@[allow-first-mix2] compile-flags: -A unused -F unused_variables
//@[forbid-deny] compile-flags: -F unused_variables -D unused_variables
//@[forbid-force-warn] compile-flags: -F unused_variables --force-warn unused_variables
//@[cap-lints-warn] compile-flags: --cap-lints warn -F unused_variables -A unused_variables
//@[cap-lints-warn] check-pass
// `-F unused` reports the lowering flag once per lint in the group.
//@ compile-flags: -Zdeduplicate-diagnostics=yes

//[forbid-first-group,forbid-first-lint,forbid-first-mix1,forbid-first-mix2,forbid-force-warn]~? WARN incompatible with previous forbid
//[forbid-first-group,forbid-first-lint,forbid-first-mix1,forbid-first-mix2,forbid-force-warn]~? WARN this was previously accepted

fn main() {
    let x = 1;
    //[forbid-first-group,allow-first-group,forbid-first-lint,allow-first-lint,forbid-first-mix1,allow-first-mix1,forbid-first-mix2,allow-first-mix2,forbid-deny,forbid-force-warn]~^ ERROR unused variable: `x`
    //[cap-lints-warn]~^^ WARN unused variable: `x`
}
