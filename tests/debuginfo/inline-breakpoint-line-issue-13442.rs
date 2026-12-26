//@ compile-flags: -g -Zinline-mir=no
//@ ignore-lldb
//@ ignore-cdb

//@ gdb-command:run
//@ gdb-check:[...]5 // #break
//@ gdb-command:bt
//@ gdb-check:#0[...]bar[...]
//@ gdb-check:#1[...]main[...]

#[inline(always)]
fn bar() -> i32 {
    5 // #break
}

fn main() {
    let _ = bar();
}
