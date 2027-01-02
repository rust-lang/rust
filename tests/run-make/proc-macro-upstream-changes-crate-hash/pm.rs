extern crate helper;
extern crate proc_macro;

use proc_macro::TokenStream;

#[proc_macro_derive(Answer)]
pub fn answer(_input: TokenStream) -> TokenStream {
    helper::tokens().parse().unwrap()
}
