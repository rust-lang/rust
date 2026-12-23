//@ check-pass
//@ compile-flags: --crate-type=lib -Zno-analysis

#![feature(no_core, rustc_attrs, decl_macro, macro_derive, lang_items)]
#![no_core]
#![allow(internal_features)]

// Without core, expanding these derives would introduce unresolved trait paths.
#[rustc_builtin_macro]
macro derive() {}
#[rustc_builtin_macro]
macro Copy() {}
#[rustc_builtin_macro]
macro Clone() {}
#[rustc_builtin_macro]
macro Default() {}
#[rustc_builtin_macro]
macro Debug() {}
#[rustc_builtin_macro]
macro Hash() {}
#[rustc_builtin_macro]
macro Ord() {}
#[rustc_builtin_macro]
macro PartialOrd() {}
#[rustc_builtin_macro]
macro Eq() {}
#[rustc_builtin_macro]
macro PartialEq() {}

use self::Debug as Print;

#[derive(Copy, Clone, Default, Print, Hash, Ord, PartialOrd, Eq, PartialEq)]
struct All(u8);

#[derive(Clone)]
enum E { A }

#[derive(Copy, Clone)]
union U { x: u8 }

fn local(_: &u8) {
    #[derive(Clone)]
    struct Local;
}

mod custom {
    use crate::derive;

    macro_rules! Debug {
        derive() { struct S; } => { pub struct Generated; };
    }

    #[derive(Debug, crate::Clone)]
    struct S;
}

pub use custom::Generated;

// Keep these after the derives and outside the paths used by AST expansion.
mod traits {
    #[lang = "copy"]
    pub trait Copy {}
    #[lang = "clone"]
    pub trait Clone {}
    #[lang = "trivial_clone"]
    pub trait TrivialClone {}
    #[lang = "default"]
    pub trait Default {}
    #[lang = "debug"]
    pub trait Debug {}
    #[lang = "hash"]
    pub trait Hash {}
    #[lang = "ord"]
    pub trait Ord {}
    #[lang = "partial_ord"]
    pub trait PartialOrd<Rhs> {}
    #[lang = "eq"]
    pub trait Eq {}
    #[lang = "partial_eq"]
    pub trait PartialEq<Rhs> {}
    #[lang = "structural_peq"]
    pub trait StructuralPartialEq {}
}
