// With `--document-hidden-items`, an enum's struct variant containing all `#[doc(hidden)]` fields
// still gets a "Fields" heading with the fields, since hidden fields are displayed with this flag.
// Counterpart of `enum-variant-fields-heading.rs`, which checks the heading is omitted without it.

//@ compile-flags: -Z unstable-options --document-hidden-items

#![crate_name = "foo"]

//@ has 'foo/enum.Foo.html'
//@ has - '//*[@id="variant.A"]' 'A'
//@ count - '//*[@id="variant.A.fields"]' 0
//@ has - '//*[@id="variant.B"]' 'B'
//@ has - '//*[@id="variant.B.fields"]/h4' 'Fields'
//@ has - '//*[@id="variant.B.field.a"]/code' 'a: u8'
pub enum Foo {
    A {},
    B {
        #[doc(hidden)]
        a: u8,
    },
}

// A tuple variant gets a "Tuple Fields" section iff it has a field that is documented;
// `--document-hidden-items` makes `doc(hidden)` N/A.
//@ has 'foo/enum.TupleFoo.html'
//@ has - '//*[@id="variant.A"]' 'A'
//@ count - '//*[@id="variant.A.fields"]' 0
//@ has - '//*[@id="variant.B"]' 'B'
//@ has - '//*[@id="variant.B.fields"]/h4' 'Tuple Fields'
//@ has - '//*[@id="variant.B.field.0"]/code' '0: u8'
//@ has - '//*[@id="variant.C"]' 'C'
//@ has - '//*[@id="variant.C.fields"]/h4' 'Tuple Fields'
//@ has - '//*[@id="variant.C.field.0"]/code' '0: u8'
//@ has - '//*[@id="variant.D"]' 'D'
//@ has - '//*[@id="variant.D.fields"]/h4' 'Tuple Fields'
//@ has - '//*[@id="variant.D.field.0"]/code' '0: u8'
//@ has - '//*[@id="variant.D.field.1"]/code' '1: u8'
pub enum TupleFoo {
    /// A variant with no fields
    A(),
    /// A variant with a documented hidden field
    B(
        /// Docs on a hidden field
        #[doc(hidden)]
        u8,
    ),
    /// A variant with a documented visible field
    C(
        /// Docs on a visible field
        u8,
    ),
    /// A variant with a documented hidden field and an undocumented visible field
    D(
        /// Docs on a hidden field
        #[doc(hidden)]
        u8,
        u8,
    ),
}
