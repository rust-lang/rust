// Regression test for <https://github.com/rust-lang/rust/issues/167511>.
// This tests that extern crates that are reexported using `pub use` are shown as
// reexported with the identifier they are accessible with, and the path they are
// exported from.
//@ aux-build: reexport-dep-self.rs

#![crate_name = "foo"]

pub mod crates {
    pub extern crate reexport_dep_self as thecrate;
}

pub mod extern_rename_crate_self {
    //@ has 'foo/extern_rename_crate_self/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use crate::crates::thecrate;'
    pub use crate::crates::thecrate::{self};
}

pub mod extern_rename_crate_self_rename {
    //@ has 'foo/extern_rename_crate_self_rename/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use crate::crates::thecrate as my_dep;'
    pub use crate::crates::thecrate::{self as my_dep};
}

pub mod extern_rename_crate_self_multi {
    //@ has 'foo/extern_rename_crate_self_multi/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use crate::crates::thecrate as my_dep;'
    //@ has 'foo/extern_rename_crate_self_multi/index.html' '//*[@class="item-table reexports"]' \
    // 'pub use crate::crates::thecrate;'
    pub use crate::crates::thecrate::{self as my_dep, self, foo};
}
