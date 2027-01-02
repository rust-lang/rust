#![deny(rustdoc::broken_intra_doc_links)]

//! [`Vec<`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec<Box<T`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec<Box<T>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec<Box<T>>>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec<T>>>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`<Vec`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec::<`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`<T>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`<invalid syntax>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec:<T>:new()`]
//~^ ERROR failed to parse
//! [`Vec<<T>>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Vec<<>>`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`Box::<T>new()`]
//~^ ERROR failed to parse
//~| ERROR unresolved link

// FIXME(#74563) support UFCS
//! [`<Vec as IntoIterator>::into_iter`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
//! [`<Vec<T> as IntoIterator>::iter`]
//~^ ERROR failed to parse
//~| ERROR unresolved link
