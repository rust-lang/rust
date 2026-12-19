//@ revisions: cpass1 bfail2
//@ compile-flags: --crate-type=lib

#![feature(partial_init_locals)]

mod inner {
    #[allow(dead_code)]
    pub struct Item {
        pub first: i32,
        #[cfg(cpass1)]
        pub second: i32,
        #[cfg(bfail2)]
        second: i32,
    }
}

pub struct DropTarget {
    pub first: i32,
    pub second: i32,
}

#[cfg(bfail2)]
impl Drop for DropTarget {
    fn drop(&mut self) {}
}

pub fn init_item() -> i32 {
    let mut item: inner::Item;
    item.first = 1; //[bfail2]~ ERROR E0381
    item.first
}

pub fn init_drop_target() -> i32 {
    let mut target: DropTarget;
    target.first = 1; //[bfail2]~ ERROR E0381
    target.first
}
