// Regression test for <https://github.com/rust-lang/rust/issues/167544>.
// Tests that inlined reexports of module-like spelled with `::{self}`
// are shown with the name they are accessible as, rather than `self`.
//@ aux-build:all-item-types.rs

#![crate_name = "foo"]

extern crate all_item_types as extern_crate;

pub mod module {
    pub mod idk {}
}

pub mod reexport_module_inline_self {
    //@ has foo/reexport_module_inline_self/index.html
    //@ has foo/reexport_module_inline_self/idk/index.html
    //@ !has foo/reexport_module_inline_self/self/index.html
    #[doc(inline)]
    pub use crate::module::idk::{self};
}

pub mod reexport_crate_inline_self {
    //@ has foo/reexport_crate_inline_self/index.html
    //@ has foo/reexport_crate_inline_self/extern_crate/index.html
    //@ !has foo/reexport_crate_inline_self/self/index.html
    #[doc(inline)]
    pub use extern_crate::{self};
}

pub enum Enum {}

pub mod reexport_enum_inline_self {
    //@ has foo/reexport_enum_inline_self/index.html
    //@ has foo/reexport_enum_inline_self/enum.Enum.html
    //@ !has foo/reexport_enum_inline_self/enum.self.html
    #[doc(inline)]
    pub use crate::Enum::{self};
}
