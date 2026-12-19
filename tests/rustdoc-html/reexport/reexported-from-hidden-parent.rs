//@ aux-build:reexported-from-hidden-parent.rs
//@ build-aux-docs

#![crate_name = "foo"]

extern crate reexported_from_hidden_parent as dep;

#[doc(hidden)]
pub mod hidden {
    pub struct Foo;
}

//@ has 'foo/struct.Foo.html'
//@ count - '//*[@class="reexport-origin"]' 0
#[doc(inline)]
pub use crate::hidden::Foo;

//@ has 'foo/struct.Bar.html'
//@ count - '//*[@class="reexport-origin"]' 0
#[doc(inline)]
pub use dep::hidden::Bar;

//@ has 'foo/struct.X.html'
// This one serves as a "marker". if the `reexport-origin` class is updated,
// then the other test in this file needs to be updated as well.
//@ count - '//*[@class="reexport-origin"]' 1
#[doc(inline)]
pub use dep::X;
