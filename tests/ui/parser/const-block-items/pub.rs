#![feature(const_block_items)]

//@ run-rustfix

pub const { //~ ERROR: can't qualify const block with `pub`
    assert!(true);
}

fn main() { }
