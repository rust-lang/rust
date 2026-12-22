use proc_macro2::{Span, TokenStream};
use quote::quote;

pub(crate) fn attribute_flag(mut input: syn::ItemEnum) -> TokenStream {
    let original_name = &input.ident;
    let attr_bit_flag_name = syn::Ident::new("AttrBitFlag", Span::call_site());

    let arms = input.variants.iter().map(|variant| {
        let variant_name = &variant.ident;
        let pattern = match variant.fields {
            syn::Fields::Named(_) | syn::Fields::Unnamed(_) => quote! { { .. } },
            syn::Fields::Unit => quote! {},
        };
        quote! {
            #original_name :: #variant_name #pattern => Self::#variant_name,
        }
    });
    let impl_ = quote! {
        impl #attr_bit_flag_name {
            #[inline]
            fn from_attr(__kind: &#original_name) -> Self {
                match __kind {
                    #(#arms)*
                }
            }
        }
    };

    input.ident = attr_bit_flag_name;
    input.attrs = Vec::new();

    for variant in &mut input.variants {
        variant.discriminant = None;
        variant.fields = syn::Fields::Unit;
        variant.attrs = Vec::new();
    }

    quote! {
        #input

        #impl_
    }
}
