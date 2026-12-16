//! Experimental (`-Zincremental-item-checks`): what single items contribute to crate-wide walks.
//! The walks only read these, so they do not run again after a change that does not affect them,
//! like most changes of function bodies.

use rustc_macros::{StableHash, TyDecodable, TyEncodable};
use rustc_span::def_id::LocalDefId;

use crate::ty::TyCtxt;

/// A step that the dead code pass takes when it visits an item, see `dead_code_refs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, StableHash, TyEncodable, TyDecodable)]
pub enum DeadCodeRef {
    /// The item is `#[rustc_trivial_field_reads]`. Comes first.
    TrivialFieldReads,
    /// Refers to a definition that may have to be visited.
    Visit(LocalDefId),
    /// Refers to a definition that is not visited.
    Use(LocalDefId),
    MarkLive(LocalDefId),
    /// The item has type errors.
    Error,
}

/// Something that is reachable if an item is, see `reachable_refs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, StableHash, TyEncodable, TyDecodable)]
pub enum ReachableRef {
    /// A definition that may have to be visited.
    Item(LocalDefId),
    /// Just a symbol.
    Symbol(LocalDefId),
}

/// The parts of the interface of a definition, see `interface_refs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, StableHash, TyEncodable, TyDecodable)]
pub enum InterfacePart {
    GenericsAndClauses,
    Type,
    Bounds,
    TraitRef,
}

impl<'tcx> TyCtxt<'tcx> {
    pub fn item_checks_enabled(self) -> bool {
        self.sess.opts.incremental.is_some()
            && !self.sess.opts.actually_rustdoc
            && rustc_data_structures::incr_experiments::item_checks()
    }

    /// `-Zincremental-experiment-verify`: compare the crate-wide walks with the original ones.
    pub fn verify_item_checks(self) -> bool {
        self.item_checks_enabled() && rustc_data_structures::incr_experiments::verify()
    }
}
