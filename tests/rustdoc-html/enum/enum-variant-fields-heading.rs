// This is a regression test for <https://github.com/rust-lang/rust/issues/118195>.
// It ensures that the "Fields" heading is not generated if no field is displayed.

#![crate_name = "foo"]

//@ has 'foo/enum.Foo.html'
//@ has - '//*[@id="variant.A"]' 'A'
//@ count - '//*[@id="variant.A.fields"]' 0
//@ has - '//*[@id="variant.B"]' 'B'
//@ count - '//*[@id="variant.B.fields"]' 0
//@ snapshot variants - '//*[@id="main-content"]/*[@class="variants"]'

pub enum Foo {
    /// A variant with no fields
    A {},
    /// A variant with hidden fields
    B { #[doc(hidden)] a: u8 },
}

// A tuple variant gets a "Tuple Fields" section iff it has a field that is both displayed and
// documented.
//@ has 'foo/enum.TupleFoo.html'
//@ has - '//*[@id="variant.A"]' 'A'
//@ count - '//*[@id="variant.A.fields"]' 0
//@ has - '//*[@id="variant.B"]' 'B'
//@ count - '//*[@id="variant.B.fields"]' 0
//@ has - '//*[@id="variant.C"]' 'C'
//@ has - '//*[@id="variant.C.fields"]/h4' 'Tuple Fields'
//@ has - '//*[@id="variant.C.field.0"]/code' '0: u8'
//@ has - '//*[@id="variant.D"]' 'D'
//@ count - '//*[@id="variant.D.fields"]' 0
//@ snapshot tuple-variants - '//*[@id="main-content"]/*[@class="variants"]'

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
