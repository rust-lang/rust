//@ compile-flags:-g
//@ disable-gdb-pretty-printers
//@ ignore-backends: gcc
//@ ignore-cdb
//@ ignore-lldb

//@ gdb-command:run
//@ gdb-command:print pair.first
//@ gdb-check:$1 = 10

//@ gdb-command:continue
//@ gdb-command:print pair
//@ gdb-check:$2 = partial_init_locals::Pair {first: 10, second: 20}
//@ gdb-command:print tuple
//@ gdb-check:$3 = (30, 40)

#![feature(partial_init_locals)]
#![allow(unused_variables)]

struct Pair {
    first: i32,
    second: i64,
}

fn main() {
    let mut pair: Pair;
    pair.first = 10;
    zzz(); // #break

    pair.second = 20;
    let mut tuple: (i32, i64);
    tuple.0 = 30;
    tuple.1 = 40;
    zzz(); // #break
}

fn zzz() {
    ()
}
