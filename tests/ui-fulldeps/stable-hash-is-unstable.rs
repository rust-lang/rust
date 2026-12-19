//@ compile-flags: -Zdeduplicate-diagnostics=yes
//@ normalize-stderr: " --> .*index.crates.io-.*/.*/src/.*\.rs" -> " --> index.crates.io-XXX/crate/src/file.rs"
extern crate rustc_data_structures;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot
extern crate rustc_macros;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot
extern crate rustc_middle;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot

use rustc_macros::StableHash;
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot

#[derive(StableHash)]
//~^ ERROR use of unstable library feature `rustc_private`
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot
//~| ERROR use of unstable library feature `rustc_private`
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot
//~| ERROR use of unstable library feature `rustc_private`
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: in this expansion of #[derive(StableHash)]
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot
//~| ERROR use of unstable library feature `rustc_private`
//~| NOTE: see issue #27812 <https://github.com/rust-lang/rust/issues/27812> for more information
//~| NOTE: this compiler was built on YYYY-MM-DD; consider upgrading it if it is out of date
//~| NOTE: marked as unstable here
//~| NOTE: this crate is being loaded from the sysroot
struct Test;

fn main() {}
