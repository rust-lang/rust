// Regression test for <https://github.com/rust-lang/rust/issues/167540>.
// Tests that the `self` in `pub use self as name` is not replaced by the module name,
// or otherwise normalized away.

//@ has 'reexport_mod_self/index.html' '//*[@class="item-table reexports"]' \
// 'pub use self as abc;'
pub use {self as abc};

pub mod idk {
    //@ has 'reexport_mod_self/idk/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use self as abc;'
    pub use {self as abc};
}
