//@ check-pass

/// [`…foo`]
//~^ WARN: failed to parse
//~| WARN: unresolved link
/// [`…bar`]
//~^ WARN: failed to parse
//~| WARN: unresolved link
/// [`Err`]
pub struct Broken {}

/// [`…`]
//~^ WARN: failed to parse
//~| WARN: unresolved link
/// [`…`]
//~^ WARN: failed to parse
//~| WARN: unresolved link
/// [`Err`]
pub struct Broken2 {}

/// [`…`][…]
//~^ WARN: failed to parse
//~| WARN: unresolved link
/// [`…`][…]
//~^ WARN: failed to parse
//~| WARN: unresolved link
/// [`Err`]
pub struct Broken3 {}

/// […………………………][Broken3]
pub struct Broken4 {}

/// [Broken3][…………………………]
//~^ WARN: failed to parse
//~| WARN: unresolved link
pub struct Broken5 {}

pub struct Err;
