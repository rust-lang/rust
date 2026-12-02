//@ edition: 2021..

use proc_macro::TokenStream;

#[proc_macro]
pub fn perform(_: TokenStream) -> TokenStream {
    // If we failed to translate the fact that `offset_of` is a forced keyword, this snippet would
    // lead to a failure in the downstream crate since the RHS would get parsed as a function call
    // and `(Box<()>,)` is not a valid expression.
    #[cfg(pass)]
    let source = "const _: usize = k#offset_of((Box<()>,), 0);";

    // If we failed to translate the fact that `branded` is a forced keyword, this snippet would
    // get accepted in the downstream crate and define a function called `branded`.
    #[cfg(fail)]
    let source = "fn k#branded() {}";

    let stream: TokenStream = source.parse().unwrap();

    stream.into_iter().collect() // force encoding and decoding
}
