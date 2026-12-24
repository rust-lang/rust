//@ compile-flags: --crate-type=lib
#![feature(const_precise_live_drops)]

struct NotConstDestruct;

impl Drop for NotConstDestruct {
    fn drop(&mut self) {}
}

pub const A1: () = {
    let mut x = None; //~ ERROR destructor of
    let mut y = Some(NotConstDestruct);
    let a = &mut x;
    let b = &mut y;
    std::mem::swap(a, b);
    std::mem::forget(y);
};
