// A derive whose output comes from a native static library linked into the
// proc-macro. The Rust source is identical across the whole test; only the C
// source of `native_value` changes, so nothing Rust-visible (HIR, metadata,
// tracked flags) changes when the proc-macro is rebuilt.

#![crate_type = "proc-macro"]

extern crate proc_macro;

use proc_macro::TokenStream;

#[link(name = "native_value", kind = "static")]
unsafe extern "C" {
    fn native_value() -> i32;
}

#[proc_macro_derive(NativeValue)]
pub fn native_value_derive(_input: TokenStream) -> TokenStream {
    let value = unsafe { native_value() };
    format!("const VALUE: i32 = {value};").parse().unwrap()
}
