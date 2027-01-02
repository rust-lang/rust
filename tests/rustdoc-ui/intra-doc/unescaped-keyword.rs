#![crate_type = "lib"]
#![deny(warnings)]

pub mod internal {
    #[allow(non_camel_case_types)]
    pub struct r#mod;

    /// See [name] for [mod], [other name] for [crate::internal::mod]
    ///
    /// [name]: mod
    /// [other name]: crate::internal::mod
    //~^^^^ ERROR failed to parse intra-doc path
    //~| ERROR failed to parse intra-doc path
    //~^^^^ ERROR failed to parse intra-doc path
    //~^^^^ ERROR failed to parse intra-doc path
    pub struct B;
}

/// See [name] for [internal::mod].
///
/// [name]: internal::mod
//~^^^ ERROR failed to parse intra-doc path
//~^^ ERROR failed to parse intra-doc path
pub struct A;

/// [`r#async`]
//~^ ERROR unresolved link
pub struct B;
