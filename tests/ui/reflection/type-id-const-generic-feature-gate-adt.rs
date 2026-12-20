//@ revisions: min_adt adt type_info type_info_min_adt type_info_adt
//@[type_info] check-pass
//@[type_info_min_adt] check-pass
//@[type_info_adt] check-pass

#![allow(dead_code)]
#![cfg_attr(min_adt, feature(min_adt_const_params))]
#![cfg_attr(adt, feature(adt_const_params))]
#![cfg_attr(type_info, feature(type_info))]
#![cfg_attr(type_info_min_adt, feature(type_info, min_adt_const_params))]
#![cfg_attr(type_info_adt, feature(type_info, adt_const_params))]

use std::any::TypeId;

fn foo<const TY: TypeId>() {}
//[min_adt]~^ ERROR use of unstable library feature `type_info`
//[adt]~^^ ERROR use of unstable library feature `type_info`

#[cfg(any(min_adt, adt, type_info_min_adt, type_info_adt))]
fn bar<const TYS: [TypeId; 2]>() {}
//[min_adt]~^ ERROR use of unstable library feature `type_info`
//[adt]~^^ ERROR use of unstable library feature `type_info`

fn main() {}
