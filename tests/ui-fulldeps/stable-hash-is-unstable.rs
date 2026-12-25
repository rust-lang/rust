//@ compile-flags: -Zdeduplicate-diagnostics=yes
//@ ignore-stage1 (FIXME: change in the stderr, remove after next nightly promotion)
extern crate rustc_data_structures;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: this crate is being loaded from the sysroot, an unstable location
//~| NOTE: issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
extern crate rustc_macros;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: this crate is being loaded from the sysroot, an unstable location
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
extern crate rustc_middle;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: this crate is being loaded from the sysroot, an unstable location
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date

use rustc_macros::StableHash;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: this crate is being loaded from the sysroot, an unstable location
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date

#[derive(StableHash)]
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: this crate is being loaded from the sysroot, an unstable location
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
struct Test;

fn main() {}
