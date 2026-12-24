//@ edition: 2021..

use proc_macro::TokenStream;

#[proc_macro]
pub fn expand_to_known_syntax(_: TokenStream) -> TokenStream {
    let stream: TokenStream = "const _: usize = k#offset_of((Box<()>,), 0);".parse().unwrap();
    stream.into_iter().collect() // force encoding and decoding
}

#[proc_macro]
pub fn expand_to_unknown_syntax(_: TokenStream) -> TokenStream {
    let stream: TokenStream = "fn k#unknown_keyword() {}".parse().unwrap();
    stream.into_iter().collect() // force encoding and decoding
}
