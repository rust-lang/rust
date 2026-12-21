extern crate proc_macro;
use proc_macro::*;

fn go(ts: TokenStream, kw: &str) -> TokenStream {
    ts.into_iter()
        .map(|mut t| {
            if let TokenTree::Group(g) = &t {
                let mut n = Group::new(g.delimiter(), go(g.stream(), kw));
                n.set_span(g.span());
                return TokenTree::Group(n);
            }
            if t.to_string() == kw {
                t.set_span(Span::call_site());
            }
            t
        })
        .collect()
}

/// Gives the `fn` keywords of the item the span of the attribute.
#[proc_macro_attribute]
pub fn fn_at_call_site(_: TokenStream, item: TokenStream) -> TokenStream {
    go(item, "fn")
}

/// Gives the return types of the item the span of the attribute.
#[proc_macro_attribute]
pub fn ret_at_call_site(_: TokenStream, item: TokenStream) -> TokenStream {
    go(item, "u32")
}

/// Generates a function whose tokens all have the span of the derive.
#[proc_macro_derive(Generate)]
pub fn generate(_: TokenStream) -> TokenStream {
    "impl D { pub fn generated(&self) -> u32 { 1 } }".parse().unwrap()
}
