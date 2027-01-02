// This test ensures that (syntactically) malformed paths will not crash rustdoc.
#![deny(rustdoc::broken_intra_doc_links)]

// This is a regression test for <https://github.com/rust-lang/rust/issues/140026>.
//! [`Type::`]
//~^ ERROR failed to parse

// This is a regression test for <https://github.com/rust-lang/rust/issues/147981>.
//! [`struct@Type@field`]
//~^ ERROR failed to parse
//~| ERROR unresolved link

//! [Type&content]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Type::field%extra`]
//~^ ERROR failed to parse
//~| ERROR unresolved link

pub struct Type { pub field: () }
