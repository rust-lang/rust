// Regression test for <https://github.com/rust-lang/rust/issues/164427>.
// This tests that extern crates that are reexported using `pub use` are shown as
// reexported with the identifier they are accessible with.
//@ aux-build: reexport-dep-self.rs

#![crate_name = "foo"]

extern crate reexport_dep_self;

pub mod extern_crate_self {
    //@ has 'foo/extern_crate_self/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use reexport_dep_self;'
    pub use reexport_dep_self::{self};
}

pub mod extern_crate_self_rename {
    //@ has 'foo/extern_crate_self_rename/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use reexport_dep_self as my_dep;'
    pub use reexport_dep_self::{self as my_dep};
}

pub mod extern_crate_self_multi {
    //@ has 'foo/extern_crate_self_multi/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use reexport_dep_self;'
    pub use reexport_dep_self::{self, foo};
}
