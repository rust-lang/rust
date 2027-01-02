#![deny(rustdoc::broken_intra_doc_links)]

/// Links to [a] [link][a]
/// And also a [third link][a]
/// And also a [reference link][b]
///
/// Other links to the same target should still emit error: [ref1] //~ERROR unresolved link to `ref1`
/// Duplicate [ref1] //~ERROR unresolved link to `ref1`
///
/// Other links to other targets should still emit error: [ref2] //~ERROR unresolved link to `ref2`
/// Duplicate [ref2] //~ERROR unresolved link to `ref2`
///
/// [a]: ref1
//~^ ERROR unresolved link to `ref1`
/// [b]: ref2
//~^ ERROR unresolved link to

/// [ref1][]
//~^ ERROR unresolved link
pub fn f() {}
