use std::any::TypeId;

fn foo<const TY: TypeId>() {}
//~^ ERROR `TypeId` is forbidden as the type of a const generic parameter

fn main() {}
