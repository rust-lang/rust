// Test `unsafe` fields in structs, unions, and named enum variants.
//
// - In the item's declaration block:
//   - `unsafe` comes after `pub` and is not emphasized.
//   - Private and `#[doc(hidden)]` `unsafe` fields are hidden in `/* private fields */`.
// - In the item's fields section:
//   - `unsafe` is emphasized with `<b>`.
//   - Visibility is not shown for an `unsafe` field.
// - Type aliases render `unsafe` fields the same way, including with generic arguments.
// - A safe field continues to render as expected with a preceding `unsafe` field.

#![allow(incomplete_features)]
#![feature(unsafe_fields)]
#![crate_name = "foo"]

//@ has 'foo/struct.Struct.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe len: usize,'
//@ has - '//pre[@class="rust item-decl"]' 'pub ptr: *const u8,'
//@ count - '//pre[@class="rust item-decl"]//b' 0
//@ matches - '//*[@id="structfield.len"]/code' '^unsafe len: usize$'
//@ has - '//*[@id="structfield.len"]/code/b' 'unsafe'
//@ matches - '//*[@id="structfield.ptr"]/code' '^ptr: \*const u8$'
pub struct Struct {
    pub unsafe len: usize,
    pub ptr: *const u8,
}

//@ has 'foo/union.Union.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe a: u8,'
//@ has - '//pre[@class="rust item-decl"]' 'pub b: u32,'
//@ count - '//pre[@class="rust item-decl"]//b' 0
//@ matches - '//*[@id="structfield.a"]/code' '^unsafe a: u8$'
//@ has - '//*[@id="structfield.a"]/code/b' 'unsafe'
//@ matches - '//*[@id="structfield.b"]/code' '^b: u32$'
pub union Union {
    pub unsafe a: u8,
    pub b: u32,
}

//@ has 'foo/enum.Enum.html'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe field: u8,'
//@ count - '//pre[@class="rust item-decl"]//b' 0
//@ matches - '//*[@id="variant.Unsafe.field.field"]/code' '^unsafe field: u8$'
//@ has - '//*[@id="variant.Unsafe.field.field"]/code/b' 'unsafe'
//@ matches - '//*[@id="variant.Safe.field.field"]/code' '^field: u8$'
pub enum Enum {
    Unsafe {
        unsafe field: u8,
    },
    Safe {
        field: u8,
    },
}

//@ has 'foo/type.StructAlias.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe len: usize,'
//@ matches - '//*[@id="structfield.len"]/code' '^unsafe len: usize$'
//@ has - '//*[@id="structfield.len"]/code/b' 'unsafe'
pub type StructAlias = Struct;

//@ has 'foo/type.UnionAlias.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe a: u8,'
//@ has - '//pre[@class="rust item-decl"]' 'pub b: u32,'
//@ matches - '//*[@id="structfield.a"]/code' '^unsafe a: u8$'
//@ has - '//*[@id="structfield.a"]/code/b' 'unsafe'
//@ matches - '//*[@id="structfield.b"]/code' '^b: u32$'
pub type UnionAlias = Union;

//@ has 'foo/type.GenericEnumAlias.html'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe value: u32,'
//@ matches - '//*[@id="variant.V.field.value"]/code' '^unsafe value: u32$'
//@ has - '//*[@id="variant.V.field.value"]/code/b' 'unsafe'
pub type GenericEnumAlias = GenericEnum<u32>;

pub enum GenericEnum<T> {
    V { unsafe value: T },
}

// A private unsafe field doesn't affect public field listing.
//@ has 'foo/struct.Hidden.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub struct Hidden { pub unsafe visible: u32, /* private fields */ }'
//@ matches - '//*[@id="structfield.visible"]/code' '^unsafe visible: u32$'
pub struct Hidden {
    pub unsafe visible: u32,
    unsafe private: u32,
}

//@ has 'foo/struct.OnlyHidden.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub struct OnlyHidden { /* private fields */ }'
pub struct OnlyHidden {
    unsafe private: u32,
}

// `#[doc(hidden)]` hides a public unsafe field the same way as privacy.
//@ has 'foo/struct.DocHidden.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub struct DocHidden { pub unsafe visible: u32, /* private fields */ }'
//@ matches - '//*[@id="structfield.visible"]/code' '^unsafe visible: u32$'
//@ count - '//*[@id="structfield.hidden"]' 0
pub struct DocHidden {
    pub unsafe visible: u32,
    #[doc(hidden)]
    pub unsafe hidden: u32,
}
