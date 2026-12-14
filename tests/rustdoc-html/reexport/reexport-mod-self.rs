//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use self as abc;'
pub use {self as abc};

pub mod idk {
    //@ has 'foo/idk/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use self as abc;'
    pub use {self as abc};
}
