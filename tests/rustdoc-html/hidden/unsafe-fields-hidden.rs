// Test `unsafe` fields in structs, unions, and named enum variants with `--document-hidden-items`.
//
// `#[doc(hidden)]` is shown and comes before `unsafe`.

//@ compile-flags: -Z unstable-options --document-hidden-items

#![allow(incomplete_features)]
#![feature(unsafe_fields)]
#![crate_name = "foo"]

//@ has 'foo/struct.DocHiddenStruct.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe visible: u32,'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe hidden: u32,'
//@ has - '//*[@id="structfield.hidden"]/code/*[@class="code-attribute"]' '#[doc(hidden)]'
//@ matches - '//*[@id="structfield.hidden"]/code' '^#\[doc\(hidden\)\]unsafe hidden: u32$'
//@ has - '//*[@id="structfield.hidden"]/code/b' 'unsafe'
pub struct DocHiddenStruct {
    pub unsafe visible: u32,
    #[doc(hidden)]
    pub unsafe hidden: u32,
}

//@ has 'foo/union.DocHiddenUnion.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe visible: u32,'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe hidden: u32,'
//@ has - '//*[@id="structfield.hidden"]/code/*[@class="code-attribute"]' '#[doc(hidden)]'
//@ matches - '//*[@id="structfield.hidden"]/code' '^#\[doc\(hidden\)\]unsafe hidden: u32$'
//@ has - '//*[@id="structfield.hidden"]/code/b' 'unsafe'
pub union DocHiddenUnion {
    pub unsafe visible: u32,
    #[doc(hidden)]
    pub unsafe hidden: u32,
}

//@ has 'foo/enum.DocHiddenEnum.html'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe visible: u32,'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe hidden: u32,'
//@ has - '//*[@id="variant.V.field.hidden"]/code/*[@class="code-attribute"]' '#[doc(hidden)]'
//@ matches - '//*[@id="variant.V.field.hidden"]/code' '^#\[doc\(hidden\)\]unsafe hidden: u32$'
//@ has - '//*[@id="variant.V.field.hidden"]/code/b' 'unsafe'
pub enum DocHiddenEnum {
    V {
        unsafe visible: u32,
        #[doc(hidden)]
        unsafe hidden: u32,
    },
}
