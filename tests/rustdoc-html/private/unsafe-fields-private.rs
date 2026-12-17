// Test `unsafe` fields in structs and unions with `--document-private-items`.
//
// - Private unsafe fields are documented.
// - The visibility of `unsafe` fields is rendered the same as it is for safe fields, testing:
//   `pub(crate)`, `pub(super)`, `pub(in module)`, and a private field.
// - Visibility is only shown in the declaration block, and not the fields section.

//@ compile-flags: --document-private-items

#![allow(incomplete_features)]
#![feature(unsafe_fields)]
#![crate_name = "foo"]

// For structs at the crate root, rustdoc lists private fields as `pub(crate)`.
// So, these items go in a module.
pub mod outer {
    //@ has 'foo/outer/struct.PrivateField.html'
    //@ has - '//pre[@class="rust item-decl"]' 'pub struct PrivateField { pub unsafe visible: u32, unsafe private: u32, }'
    //@ matches - '//*[@id="structfield.private"]/code' '^unsafe private: u32$'
    //@ has - '//*[@id="structfield.private"]/code/b' 'unsafe'
    //@ matches - '//*[@id="structfield.visible"]/code' '^unsafe visible: u32$'
    pub struct PrivateField {
        pub unsafe visible: u32,
        unsafe private: u32,
    }

    pub mod middle {
        pub mod inner {
            //@ has 'foo/outer/middle/inner/struct.RestrictedFields.html'
            //@ has - '//pre[@class="rust item-decl"]' 'pub struct RestrictedFields { pub(crate) unsafe in_crate: u32, pub(super) unsafe in_super: u32, pub(in outer) unsafe in_path: u32, }'
            //@ matches - '//*[@id="structfield.in_crate"]/code' '^unsafe in_crate: u32$'
            //@ matches - '//*[@id="structfield.in_super"]/code' '^unsafe in_super: u32$'
            //@ matches - '//*[@id="structfield.in_path"]/code' '^unsafe in_path: u32$'
            //@ has - '//*[@id="structfield.in_crate"]/code/b' 'unsafe'
            pub struct RestrictedFields {
                pub(crate) unsafe in_crate: u32,
                pub(super) unsafe in_super: u32,
                pub(in crate::outer) unsafe in_path: u32,
            }
        }
    }
}

//@ has 'foo/union.Union.html'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe a: u8,'
//@ has - '//*[@id="structfield.a"]/code/b' 'unsafe'
pub union Union {
    unsafe a: u8,
    b: u32,
}

//@ has 'foo/struct.PrivateStruct.html'
//@ has - '//pre[@class="rust item-decl"]' 'unsafe field: u32,'
//@ has - '//*[@id="structfield.field"]/code/b' 'unsafe'
struct PrivateStruct {
    unsafe field: u32,
}
