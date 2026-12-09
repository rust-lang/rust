//@ memory-limit: 1G
// Compiler:

// Each of the 256 calls below unwinds to a cleanup that drops every guard declared before it. A
// backend that copies that cleanup for each call emits about 33,000 blocks and runs out of memory.

#![crate_type = "lib"]

pub struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        std::hint::black_box(self);
    }
}

macro_rules! double {
    ($($statements:tt)*) => {
        $($statements)*
        $($statements)*
    };
}

pub fn many_cleanups(may_unwind: fn()) {
    double! { double! { double! { double! { double! { double! { double! { double! {
        let _guard = Guard;
        may_unwind();
    } } } } } } } }
}
