#![crate_type = "lib"]
#![feature(stmt_expr_attributes)]
#![allow(unused_attributes)]

pub mod inner_mod {
    pub fn item() {}
}

#[doc(alias = "my_fn")] //~ ERROR `#[doc(alias = "my_fn"]` is the same as the item's name
pub fn my_fn() {}

#[doc(alias = "Renamed")] //~ ERROR `#[doc(alias = "Renamed"]` is the same as the item's name
pub use inner_mod as Renamed;

pub mod uses {
    #[doc(alias = "inner_mod")] //~ ERROR `#[doc(alias = "inner_mod"]` is the same as the item's name
    pub use crate::inner_mod;

    #[doc(alias = "glob_alias")]
    pub use crate::inner_mod::*;

    #[doc(alias = "nested_alias")]
    pub use crate::inner_mod::{item as _};
}

#[doc(alias = "MyTrait")] //~ ERROR `#[doc(alias = "MyTrait"]` is the same as the item's name
pub trait MyTrait {
    #[doc(alias = "AssocTy")] //~ ERROR `#[doc(alias = "AssocTy"]` is the same as the item's name
    type AssocTy;

    #[doc(alias = "ASSOC_CONST")] //~ ERROR `#[doc(alias = "ASSOC_CONST"]` is the same as the item's name
    const ASSOC_CONST: u32;
}

#[doc(alias = "MyEnum")] //~ ERROR `#[doc(alias = "MyEnum"]` is the same as the item's name
pub enum MyEnum {
    #[doc(alias = "MyVariant")] //~ ERROR `#[doc(alias = "MyVariant"]` is the same as the item's name
    MyVariant,
}

pub struct MyStruct {
    #[doc(alias = "my_field")] //~ ERROR `#[doc(alias = "my_field"]` is the same as the item's name
    pub my_field: u32,
}

impl MyStruct {
    #[doc(alias = "my_method")] //~ ERROR `#[doc(alias = "my_method"]` is the same as the item's name
    pub fn my_method(&self) {}
}

#[doc(alias = "MY_CONST")] //~ ERROR `#[doc(alias = "MY_CONST"]` is the same as the item's name
pub const MY_CONST: u32 = 0;

#[doc(alias = "MY_STATIC")] //~ ERROR `#[doc(alias = "MY_STATIC"]` is the same as the item's name
pub static MY_STATIC: u32 = 0;

#[doc(alias = "MyAlias")] //~ ERROR `#[doc(alias = "MyAlias"]` is the same as the item's name
pub type MyAlias = u32;

#[doc(alias = "my_mod")] //~ ERROR `#[doc(alias = "my_mod"]` is the same as the item's name
pub mod my_mod {}

#[doc(alias = "my_macro")] //~ ERROR `#[doc(alias = "my_macro"]` is the same as the item's name
#[macro_export]
macro_rules! my_macro {
    () => {};
}

pub fn bad_expr_locations() {
    let _c = #[doc(alias = "closure")] || {};
    //~^ ERROR `#[doc(alias = "...")]` isn't allowed on closure

    #[doc(alias = "loop")]
    //~^ ERROR `#[doc(alias = "...")]` isn't allowed on expression
    loop {
        #[doc(alias = "break")]
        //~^ ERROR `#[doc(alias = "...")]` isn't allowed on expression
        break;
    }

    #[doc(alias = "while")]
    //~^ ERROR `#[doc(alias = "...")]` isn't allowed on expression
    while false {}

    #[doc(alias = "for")]
    //~^ ERROR `#[doc(alias = "...")]` isn't allowed on expression
    for _ in 0..1 {}
}
