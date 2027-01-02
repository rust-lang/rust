extern crate proc_macro;

use proc_macro::{Delimiter, Group, Span, TokenStream, TokenTree};

/// Like `quote!(|| { #input })`.
#[proc_macro]
pub fn closure(input: TokenStream) -> TokenStream {
    wrap("||", input, Span::call_site())
}

/// Like `quote_spanned!(span => || { #input })` with the span of the first token.
#[proc_macro]
pub fn spanned_closure(input: TokenStream) -> TokenStream {
    let span = first(&input);
    wrap("||", input, span)
}

/// Like `quote_spanned!(span => async { #input })` with the span of the first token.
#[proc_macro]
pub fn spanned_block(input: TokenStream) -> TokenStream {
    let span = first(&input);
    wrap("async", input, span)
}

/// Turns `async fn f() { .. }` into `async { .. }`.
#[proc_macro]
pub fn fn_to_block(input: TokenStream) -> TokenStream {
    let tokens = input.into_iter().collect::<Vec<_>>();
    tokens.first().into_iter().chain(tokens.last()).cloned().collect()
}

fn first(input: &TokenStream) -> Span {
    input.clone().into_iter().next().unwrap().span()
}

fn wrap(before: &str, input: TokenStream, span: Span) -> TokenStream {
    let body = TokenTree::from(Group::new(Delimiter::Brace, input));
    let tokens = before.parse::<TokenStream>().unwrap().into_iter().chain([body]);
    tokens
        .map(|mut token| {
            token.set_span(span);
            token
        })
        .collect()
}
