use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, parse_macro_input};

pub(crate) fn setters_derive(ts: proc_macro::TokenStream) -> proc_macro::TokenStream {
    setters_derive_body(parse_macro_input!(ts as DeriveInput))
        .unwrap_or_else(|err| err.into_compile_error())
        .into()
}

pub(crate) fn setters_derive_body(input: DeriveInput) -> syn::Result<TokenStream> {
    let sp = input.span();
    let Data::Struct(data) = input.data else {
        return Err(syn::Error::new(sp, "`derive(Setters)` only supports structs"));
    };
    let mut methods = TokenStream::new();
    'fields: for field in data.fields {
        for attr in field.attrs {
            if attr.path().is_ident("setters") {
                attr.parse_nested_meta(|meta| {
                    if meta.path.is_ident("skip") {
                        Ok(())
                    } else {
                        Err(syn::Error::new(attr.span(), "unknown helper attribute"))
                    }
                })?;

                continue 'fields;
            }
        }
        let Some(ident) = field.ident else {
            return Err(syn::Error::new(sp, "`derive(Setters)` doesn't support tuple structs"));
        };
        let ty = field.ty;
        methods.extend(quote! {
            #[must_use]
            pub fn #ident(mut self, value: #ty) -> Self {
                self.#ident = value;
                self
            }
        });
    }
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let ident = input.ident;
    Ok(quote! {
        impl #impl_generics #ident #ty_generics #where_clause {
            #methods
        }
    })
}
