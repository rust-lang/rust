//@ edition:2018
#![feature(import_trait_associated_functions)]

trait GenericTrait<T> {
    fn foo() -> String;
    fn baz<U>() -> String;
    fn with_args(a: i32, b: i32) -> String;
    fn with_trait_param(param: T) -> String;
}

use GenericTrait::{baz, foo, foo as bar, with_args, with_trait_param};
use From::from;

mod m {
    pub(super) use super::GenericTrait::foo;
}

trait NonGeneric {
    fn non_generic() -> String;
}
use NonGeneric::non_generic;

trait Make {
    fn make() -> Self;
}
use Make::make;

trait GenericMethod {
    fn generic_method<T: Default>(&self) -> String;
}
struct SingleImpl;
impl GenericMethod for SingleImpl {
    fn generic_method<T: Default>(&self) -> String {
        String::new()
    }
}
use GenericMethod::generic_method;

struct MultiImpl;
trait Ambiguous<T> {
    fn ambiguous(&self) -> String;
}
impl Ambiguous<i32> for MultiImpl {
    fn ambiguous(&self) -> String {
        String::new()
    }
}
impl Ambiguous<u32> for MultiImpl {
    fn ambiguous(&self) -> String {
        String::new()
    }
}
use Ambiguous::ambiguous;

trait WithImplTrait {
    fn with_impl_trait(_: impl Copy) -> String;
}
use WithImplTrait::with_impl_trait;

fn test_generic_trait() {
    let _ = foo();
    //~^ ERROR type annotations needed
}

fn test_alias() {
    let _ = bar();
    //~^ ERROR type annotations needed
}

fn test_turbofish() {
    let _ = baz::<i32>();
    //~^ ERROR type annotations needed
}

fn test_with_args() {
    let _ = with_args(1, 2);
    //~^ ERROR type annotations needed
}

fn test_mod_reexport() {
    let _ = m::foo();
    //~^ ERROR type annotations needed
}

fn test_non_generic_trait() {
    let _ = non_generic();
    //~^ ERROR type annotations needed
}

fn test_named_let_binding() {
    let _x = make();
    //~^ ERROR type annotations needed
}

fn test_method_type_param() {
    let _ = generic_method(&SingleImpl);
    //~^ ERROR type annotations needed
}

fn test_multiple_impls() {
    let _ = ambiguous(&MultiImpl);
    //~^ ERROR type annotations needed
}

fn test_trait_param_known() {
    let _ = with_trait_param(1i32);
    //~^ ERROR type annotations needed
}

fn test_impl_trait_arg() {
    let _ = with_impl_trait(1);
    //~^ ERROR type annotations needed
}

fn take_fn_ptr(_: fn() -> String) {}

fn test_fn_item_arg() {
    take_fn_ptr(foo);
    //~^ ERROR type annotations needed
}

fn take_impl_fn(_: impl Fn(String) -> String) {}

fn test_valid_impl_fn_arg() {
    take_impl_fn(from);
}

fn test_valid_typed_let() {
    let _: String = from("hi");
}

fn main() {}
