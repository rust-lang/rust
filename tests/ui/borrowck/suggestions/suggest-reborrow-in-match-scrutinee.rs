//@ run-rustfix
// Issue #82453.
#![allow(unused)]

fn foo(val: &mut bool) {
    match (val, true) {
        _ => { val; } //~ ERROR: use of moved value
    }
}
fn main() {
    foo(&mut true);
}
