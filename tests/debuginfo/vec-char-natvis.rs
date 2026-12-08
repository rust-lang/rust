//@ compile-flags: -g
//@ only-msvc
//@ min-cdb-version: 10.0.18317.1001

// This tests Natvis visualizers for collections of `char` (4-byte `char32_t` stride).
//@ cdb-command: g

//@ cdb-command: dx vec_char
//@ cdb-check:vec_char [...] : { len=0x3 } [Type: alloc::vec::Vec<char,alloc::alloc::Global>]
//@ cdb-check:    [len]            : 0x3 [Type: unsigned [...]]
//@ cdb-check:    [capacity]       : [...] [Type: unsigned [...]]
//@ cdb-check:    [0]              : 0x72 'r' [Type: char32_t]
//@ cdb-check:    [1]              : 0x67 'g' [Type: char32_t]
//@ cdb-check:    [2]              : 0x62 'b' [Type: char32_t]

//@ cdb-command: dx vecdeque_char
//@ cdb-check:vecdeque_char    : { len=0x2 } [Type: alloc::collections::vec_deque::VecDeque<char,alloc::alloc::Global>]
//@ cdb-check:    [len]            : 0x2 [Type: unsigned [...]]
//@ cdb-check:    [capacity]       : [...] [Type: unsigned [...]]
//@ cdb-check:    [0x0]            : 0x61 'a' [Type: char32_t]
//@ cdb-check:    [0x1]            : 0x62 'b' [Type: char32_t]

use std::collections::VecDeque;

fn main() {
    let vec_char: Vec<char> = "rgb".chars().collect();
    let mut vecdeque_char: VecDeque<char> = VecDeque::with_capacity(4);
    vecdeque_char.push_back('a');
    vecdeque_char.push_back('b');

    _zzz(); // #break
}

fn _zzz() {
    ()
}
