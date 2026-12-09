// Test that `unsafe` fields render the same when their type is re-exported from another crate.

//@ aux-build:unsafe-fields.rs
#![crate_name = "foo"]

extern crate unsafe_fields;

//@ has 'foo/struct.Struct.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub struct Struct { pub unsafe len: usize, pub ptr: *const u8, /* private fields */ }'
//@ matches - '//*[@id="structfield.len"]/code' '^unsafe len: usize$'
//@ has - '//*[@id="structfield.len"]/code/b' 'unsafe'
//@ matches - '//*[@id="structfield.ptr"]/code' '^ptr: \*const u8$'
pub use unsafe_fields::Struct;

//@ has 'foo/union.Union.html'
//@ has - '//pre[@class="rust item-decl"]' 'pub unsafe a: u8,'
//@ has - '//*[@id="structfield.a"]/code/b' 'unsafe'
pub use unsafe_fields::Union;

//@ has 'foo/enum.Enum.html'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe field: u8,'
//@ has - '//*[@id="variant.Unsafe.field.field"]/code/b' 'unsafe'
pub use unsafe_fields::Enum;
