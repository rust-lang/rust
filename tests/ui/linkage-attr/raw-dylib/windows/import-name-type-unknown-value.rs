//@ add-minicore
//@ compile-flags: --target i686-pc-windows-msvc
//@ needs-llvm-components: x86
//@ ignore-backends: gcc
#![feature(no_core, rustc_attrs, lang_items)]
#![no_core]
#![crate_type = "lib"]

#[link(name = "foo", kind = "raw-dylib", import_name_type = "unknown")]
//~^ ERROR malformed
extern "C" { }

//@ reference: items.extern.attributes.link.import_name_type.values
