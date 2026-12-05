//@ compile-flags: -Z unstable-options --document-hidden-items

#![allow(incomplete_features)]
#![feature(unsafe_fields)]
#![crate_name = "foo"]

//@ has 'foo/struct.DocHidden.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe visible: u32,'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe hidden: u32,'
// `#[doc(hidden)]` comes before `unsafe`.
//@ has - '//*[@id="structfield.hidden"]/code/*[@class="code-attribute"]' '#[doc(hidden)]'
//@ matches - '//*[@id="structfield.hidden"]/code' '^#\[doc\(hidden\)\]unsafe hidden: u32$'
//@ has - '//*[@id="structfield.hidden"]/code/b' 'unsafe'
pub struct DocHidden {
    pub unsafe visible: u32,
    #[doc(hidden)]
    pub unsafe hidden: u32,
}
