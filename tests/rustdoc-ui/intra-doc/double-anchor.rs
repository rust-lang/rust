//@ check-pass

// regression test for #73264
/// docs [label][with#anchor#error]
//~^ WARNING failed to parse
//~| WARNING unresolved link
pub struct S;
