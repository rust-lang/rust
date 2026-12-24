// This test ensures that private reexports (`pub(crate)`) are displayed the same as other
// reexports.

//@ aux-build: reexport-private-nested-dep.rs
//@ compile-flags: -Zunstable-options --document-private-items --document-hidden-items

#![crate_name = "foo"]

extern crate reexport_private_nested_dep;

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::m3;'
#[doc(no_inline)]
pub use reexport_private_nested_dep::m3::{self};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::Foo3;'
#[doc(no_inline)]
pub use reexport_private_nested_dep::{Foo3};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::Enum::A;'
#[doc(no_inline)]
pub use reexport_private_nested_dep::Enum::{A};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::m3::i3;'
//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::m3::B3;'
#[doc(no_inline)]
pub use reexport_private_nested_dep::m3::{i3::{self}, B3};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub(crate) use reexport_private_nested_dep::m;'
pub(crate) use reexport_private_nested_dep::m::{self};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub(crate) use reexport_private_nested_dep::Foo;'
pub(crate) use reexport_private_nested_dep::{Foo};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub(crate) use reexport_private_nested_dep::Enum::B;'
pub(crate) use reexport_private_nested_dep::Enum::{B};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub(crate) use reexport_private_nested_dep::m::i1;'
//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub(crate) use reexport_private_nested_dep::m::B1;'
pub(crate) use reexport_private_nested_dep::m::{i1::{self}, B1};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::m2;'
#[doc(hidden)]
pub use reexport_private_nested_dep::m2::{self};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::Foo2;'
#[doc(hidden)]
pub use reexport_private_nested_dep::{Foo2};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::Enum::C;'
#[doc(hidden)]
pub use reexport_private_nested_dep::Enum::{C};

//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::m2::i2;'
//@ has 'foo/index.html' '//*[@class="item-table reexports"]' \
// 'pub use reexport_private_nested_dep::m2::B2;'
#[doc(hidden)]
pub use reexport_private_nested_dep::m2::{i2::{self}, B2};
