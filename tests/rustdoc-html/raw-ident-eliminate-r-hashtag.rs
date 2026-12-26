#![crate_type = "lib"]
#![allow(rustdoc::broken_intra_doc_links)]

pub mod internal {
    //@ has 'raw_ident_eliminate_r_hashtag/internal/struct.mod.html'
    #[allow(non_camel_case_types)]
    pub struct r#mod;

    /// See [one name], [other name]
    ///
    /// [one name]: mod
    /// [other name]: crate::internal::mod
    //@ has 'raw_ident_eliminate_r_hashtag/internal/struct.B.html' '//*a[@href="struct.mod.html"]' 'one name'
    //@ has 'raw_ident_eliminate_r_hashtag/internal/struct.B.html' '//*a[@href="struct.mod.html"]' 'other name'
    pub struct B;
}

/// See [name].
///
/// [name]: internal::mod
//@ has 'raw_ident_eliminate_r_hashtag/struct.A.html' '//*a[@href="internal/struct.mod.html"]' 'name'
pub struct A;
