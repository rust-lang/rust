#![feature(prelude_import)]
#![allow(internal_features)]

mod prelude {}

//@ is "$.index[?(@.inner.use.source=='prelude')].attrs" '["prelude_import"]'
#[prelude_import]
pub use prelude::*;
