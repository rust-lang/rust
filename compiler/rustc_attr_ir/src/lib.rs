//! Data structures for representing parsed attributes in the Rust compiler.
//!
//! For detailed documentation about attribute processing,
//! see [rustc_attr_parsing](../rustc_attr_parsing/index.html).

// tidy-alphabetical-start
#![expect(internal_features, reason = "rustdoc_internals, for documenting attributes")]
#![feature(const_default)]
#![feature(const_trait_impl)]
#![feature(default_field_values)]
#![feature(derive_const)]
#![feature(exhaustive_patterns)]
#![feature(impl_restriction)]
#![feature(rustdoc_internals)]
#![feature(variant_count)]
#![recursion_limit = "256"]
// tidy-alphabetical-end

pub use attr::*;
pub use data_structures::*;
pub use diagnostic::AttrErrorGuaranteed;
pub use encode_cross_crate::EncodeCrossCrate;
pub use lang_items::*;
pub use pretty_printing::PrintAttribute;
pub use stability::*;

mod attr;
mod canonical_symbols;
mod data_structures;
pub mod diagnostic;
pub mod diagnostic_items;
mod encode_cross_crate;
pub mod lang_items;
pub mod lint;
mod pretty_printing;
mod stability;
pub mod target;
pub mod weak_lang_items;

/// A trait for types that can provide a list of attributes given a `TyCtxt`.
///
/// It is an implementation detail of the [`find_attr!`] macro to be able to accept either a
/// [`DefId`], [`LocalDefId`], [`OwnerId`], or [`HirId`]. It is defined here with a generic `Tcx`
/// because this crate can't depend on `rustc_middle`. The concrete implementations are in
/// `rustc_middle`.
///
/// Not to be confused with [`rustc_ast::ast_traits::HasAttrs`].
///
/// [`DefId`]: rustc_span::def_id::DefId
/// [`LocalDefId`]: rustc_span::def_id::LocalDefId
/// [`OwnerId`]: ../rustc_hir/struct.OwnerId.html
/// [`HirId`]: ../rustc_hir/struct.HirId.html
pub trait HasAttrs<'tcx, Tcx> {
    fn get_attrs(self, tcx: &Tcx) -> Option<&'tcx crate::AttributesList<'tcx>>;
}

/// Finds attributes by pattern matching.
///
/// A little like `matches` but for attributes.
///
/// Note that this macro accepts several "id" types: [`DefId`], [`LocalDefId`], [`OwnerId`] and
/// [`HirId`].
///
/// # Examples
///
/// It is most commonly used to check whether something has an attribute or to get its contents
/// if it is present:
/// ```rust,ignore (illustrative)
/// let is_naked: bool = find_attr!(tcx, def_id, Naked(..));
///
/// let is_visible: bool = find_attr!(tcx, def_id, Doc(doc) if doc.hidden.is_none());
///
/// let link_name: Option<Symbol> = find_attr!(tcx, def_id, LinkName { name, .. } => *name);
/// ```
///
/// Another common case is finding attributes applied to the root of the current crate.
/// For that, use the shortcut:
///
/// ```rust, ignore (illustrative)
/// find_attr!(tcx, crate, <pattern>)
/// ```
///
/// If you already have a list of attributes in scope, you can also use that:
///
/// ```rust,ignore (illustrative)
/// let attrs = <list of attributes>;
///
/// // finds the repr attribute
/// if let Some(r) = find_attr!(attrs, Repr(r) => r) {
///
/// }
///
/// // checks if one has matched
/// if find_attr!(attrs, Repr(_)) {
///
/// }
/// ```
///
/// [`DefId`]: rustc_span::def_id::DefId
/// [`LocalDefId`]: rustc_span::def_id::LocalDefId
/// [`OwnerId`]: ../rustc_hir/struct.OwnerId.html
/// [`HirId`]: ../rustc_hir/struct.HirId.html
#[macro_export]
macro_rules! find_attr {
    ($tcx: expr, crate, $($matcher:tt)*) => {
        $crate::find_attr!($tcx.hir_krate_attrs(), $($matcher)*)
    };

    ($tcx: expr, $id: expr, $($matcher:tt)*) => {
        $crate::find_attr!(
            $crate::HasAttrs::get_attrs($id, &$tcx),
            $($matcher)*
        )
    };

    ($attributes_list: expr, $($matcher:tt)*) => {
        $crate::find_attr_find_guard!(
            [ $attributes_list ] []
            $($matcher)*
        )
    };

    // No custom pattern:
    (@final [ $attributes_list: expr ] [ $( [ $attr:ident $( { .. } )? $( ( .. ) )? ] )+ ] => $e: expr) => {{
        if let Some(attrs) = $crate::AttrList::get($attributes_list)
            && (false $( || $crate::AttributesList::is_set(attrs, $crate::AttrBitFlag::$attr) )*)
        {
            // assert!(
            //     $crate::AttributesList::find_without_flag(attrs, |kind| {
            //         #[allow(unused_imports)]
            //         use $crate::AttributeKind::*;
            //         if let $($attr { .. })|+ = kind {
            //             Some(())
            //         } else {
            //             None
            //         }
            //     })
            //     .is_some(),
            //     "expected no pattern, not found: {attrs:#?}",
            // );
            Some($e)
        } else {
            None
        }
    }};

    (@final [ $attributes_list: expr ] [ $( [ $attr:ident $($attr_pat:tt)? ] )+ ] $(if $guard: expr)? => $e: expr) => {{
        if let Some(attrs) = $crate::AttrList::get($attributes_list)
            && (false $( || $crate::AttributesList::is_set(attrs, $crate::AttrBitFlag::$attr) )*)
        {
            // assert!(
            //     $crate::AttributesList::find_without_flag(attrs, |kind| {
            //         #[allow(unused_imports)]
            //         use $crate::AttributeKind::*;
            //         #[allow(unreachable_patterns)]
            //         if let $($attr { .. })|+ = kind {
            //             Some(())
            //         } else {
            //             None
            //         }
            //     })
            //     .is_some(),
            //     "expected pattern, not found: {attrs:#?}",
            // );
            $crate::AttributesList::find_without_flag(attrs, |kind| {
                #[allow(unused_imports)]
                use $crate::AttributeKind::*;
                if let $($attr $($attr_pat)?)|+ = kind $(&& $guard)? {
                    Some($e)
                } else {
                    None
                }
            })
        } else {
            None
        }
    }};
}

#[doc(hidden)]
pub impl(self) trait AttrList<'tcx> {
    fn get(self) -> Option<&'tcx AttributesList<'tcx>>;
}

impl<'tcx> AttrList<'tcx> for &'tcx AttributesList<'tcx> {
    #[inline(always)]
    fn get(self) -> Option<&'tcx AttributesList<'tcx>> {
        Some(self)
    }
}

impl<'tcx> AttrList<'tcx> for Option<&'tcx AttributesList<'tcx>> {
    #[inline(always)]
    fn get(self) -> Option<&'tcx AttributesList<'tcx>> {
        self
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! find_attr_find_guard {
    ( $head:tt [ $($pat:tt)* ] ) => {
        $crate::find_attr!(
            @final $head
            [ $($pat)* ] => ()
        ).is_some()
    };
    ( $head:tt [ $($pat:tt)* ] => $e: expr ) => {
        $crate::find_attr!(
            @final $head
            [ $($pat)* ] => $e
        )
    };
    ( $head:tt [ $($pat:tt)* ] if $guard: expr ) => {
        $crate::find_attr!(
            @final $head
            [ $($pat)* ]
            if $guard => ()
        ).is_some()
    };
    ( $head:tt [ $($pat:tt)* ] if $guard: expr => $e: expr ) => {
        $crate::find_attr!(
            @final $head
            [ $($pat)* ]
            if $guard => $e
        )
    };
    ( $head:tt [ $($pats:tt)* ] $attr_kind:ident { $($variant_pat:tt)* } $($tail:tt)* ) => {
        $crate::find_attr_find_guard!(
            $head
            [ $($pats)* [ $attr_kind { $($variant_pat)* } ] ]
            $($tail)*
        )
    };
    ( $head:tt [ $($pats:tt)* ] $attr_kind:ident ( $($variant_pat:tt)* ) $($tail:tt)* ) => {
        $crate::find_attr_find_guard!(
            $head
            [ $($pats)* [ $attr_kind ( $($variant_pat)* ) ] ]
            $($tail)*
        )
    };
    ( $head:tt [ $($pats:tt)* ] $attr_kind:ident $($tail:tt)* ) => {
        $crate::find_attr_find_guard!(
            $head
            [ $($pats)* [ $attr_kind ] ]
            $($tail)*
        )
    };
    ( $head:tt [ $($pats:tt)* ] | $($tail:tt)* ) => {
        $crate::find_attr_find_guard!(
            $head
            [ $($pats)* ]
            $($tail)*
        )
    };
}

include!("attribute_docs.rs");
