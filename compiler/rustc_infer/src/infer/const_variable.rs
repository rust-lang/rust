use std::cmp;
use std::marker::PhantomData;
use std::ops::Range;

use rustc_data_structures::undo_log::Rollback;
use rustc_data_structures::{snapshot_vec as sv, unify as ut};
use rustc_hir::def_id::DefId;
use rustc_index::IndexVec;
use rustc_middle::ty;
use rustc_span::{Span, bug};
use tracing::debug;

use crate::infer::InferCtxtUndoLogs;

impl<'tcx> Rollback<sv::UndoLog<ut::Delegate<ConstVidKey<'tcx>>>> for ConstVariableStorage<'tcx> {
    fn reverse(&mut self, undo: sv::UndoLog<ut::Delegate<ConstVidKey<'tcx>>>) {
        self.unification_table.reverse(undo)
    }
}

#[derive(Clone, Default)]
pub(crate) struct ConstVariableStorage<'tcx> {
    /// The origins of each const variable.
    values: IndexVec<ty::ConstVid, ConstVariableData>,
    /// Two variables are unified in `unification_table` when we have a
    /// constraint `?X == ?Y`. This table also stores, for each key,
    /// the known value.
    unification_table: ut::UnificationTableStorage<ConstVidKey<'tcx>>,
}

pub(crate) struct ConstVariableTable<'a, 'tcx> {
    storage: &'a mut ConstVariableStorage<'tcx>,

    undo_log: &'a mut InferCtxtUndoLogs<'tcx>,
}

#[derive(Copy, Clone, Debug)]
pub struct ConstVariableOrigin {
    pub span: Span,
    /// `DefId` of the const parameter this was instantiated for, if any.
    ///
    /// This should only be used for diagnostics.
    pub param_def_id: Option<DefId>,
}

#[derive(Clone)]
pub(crate) struct ConstVariableData {
    origin: ConstVariableOrigin,
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum ConstVariableValue<'tcx> {
    Known { value: ty::Const<'tcx> },
    Unknown { origin: ConstVariableOrigin, universe: ty::UniverseIndex },
}

impl<'tcx> ConstVariableValue<'tcx> {
    /// If this value is known, returns the const it is known to be.
    /// Otherwise, `None`.
    pub(crate) fn known(&self) -> Option<ty::Const<'tcx>> {
        match *self {
            ConstVariableValue::Unknown { .. } => None,
            ConstVariableValue::Known { value } => Some(value),
        }
    }

    pub(crate) fn is_unknown(&self) -> bool {
        match *self {
            ConstVariableValue::Unknown { .. } => true,
            ConstVariableValue::Known { .. } => false,
        }
    }
}

impl<'tcx> ConstVariableStorage<'tcx> {
    #[inline]
    pub(crate) fn with_log<'a>(
        &'a mut self,
        undo_log: &'a mut InferCtxtUndoLogs<'tcx>,
    ) -> ConstVariableTable<'a, 'tcx> {
        ConstVariableTable { storage: self, undo_log }
    }

    pub(crate) fn unification_table_ref(&self) -> &ut::UnificationTableStorage<ConstVidKey<'tcx>> {
        &self.unification_table
    }

    pub(super) fn finalize_rollback(&mut self) {
        debug_assert!(self.values.len() >= self.unification_table.len());
        self.values.truncate(self.unification_table.len());
    }
}

impl<'tcx> ConstVariableTable<'_, 'tcx> {
    /// Returns the origin that was given when `vid` was created.
    ///
    /// Note that this function does not return care whether
    /// `vid` has been unified with something else or not.
    pub(crate) fn var_origin(&self, vid: ty::ConstVid) -> ConstVariableOrigin {
        self.storage.values[vid].origin
    }

    /// Records that `a == b`.
    ///
    /// Precondition: neither `a` nor `b` are known.
    pub(crate) fn equate(&mut self, a: ty::ConstVid, b: ty::ConstVid) {
        debug_assert!(self.probe(a).is_unknown());
        debug_assert!(self.probe(b).is_unknown());
        self.unification_table().union(a, b);
    }

    /// Instantiates `vid` with the const `ct`.
    ///
    /// Precondition: `vid` must not have been previously instantiated.
    pub(crate) fn instantiate(&mut self, vid: ty::ConstVid, ct: ty::Const<'tcx>) {
        let vid = self.root_var(vid);
        debug_assert!(!ct.is_ct_var(), "instantiating const var with var: {vid:?} {ct:?}");
        debug_assert!(self.probe(vid).is_unknown());
        debug_assert!(
            self.unification_table().probe_value(vid).is_unknown(),
            "instantiating const variable `{vid:?}` twice: new-value = {ct:?}, old-value={:?}",
            self.unification_table().probe_value(vid)
        );
        self.unification_table().union_value(vid, ConstVariableValue::Known { value: ct });
    }

    /// Creates a new const variable.
    ///
    /// - `origin`: indicates *why* the const variable was created.
    ///   The code in this module doesn't care, but it can be useful
    ///   for improving error messages.
    pub(crate) fn new_var(
        &mut self,
        universe: ty::UniverseIndex,
        origin: ConstVariableOrigin,
    ) -> ty::ConstVid {
        let vid = self.storage.values.push(ConstVariableData { origin });

        let u_vid =
            self.unification_table().new_key(ConstVariableValue::Unknown { origin, universe });
        debug_assert_eq!(vid, u_vid.vid);

        debug!("new_var(vid={:?}, universe={:?}, origin={:?})", vid, universe, origin);

        vid
    }

    /// Returns the number of const variables created thus far.
    pub(crate) fn num_vars(&self) -> usize {
        self.storage.values.len()
    }

    /// Returns the "root" variable of `vid` in `unification_table`.
    /// All const variables that have been equated will yield the same root
    /// variable (per the union-find algorithm), so `root_var(a) == root_var(b)`
    /// implies that `a == b` (transitively).
    pub(crate) fn root_var(&mut self, vid: ty::ConstVid) -> ty::ConstVid {
        self.unification_table().find(vid).vid
    }

    /// Retrieves the const to which `vid` has been instantiated, if
    /// any.
    pub(crate) fn probe(&mut self, vid: ty::ConstVid) -> ConstVariableValue<'tcx> {
        self.inlined_probe(vid)
    }

    /// An always-inlined variant of `probe`, for very hot call sites.
    #[inline(always)]
    pub(crate) fn inlined_probe(&mut self, vid: ty::ConstVid) -> ConstVariableValue<'tcx> {
        self.unification_table().inlined_probe_value(vid)
    }

    /// Retrieves the const to which `vid` has been instantiated, if
    /// any, along with the root `vid`.
    pub(crate) fn probe_with_root_vid(
        &mut self,
        vid: ty::ConstVid,
    ) -> (ty::ConstVid, ConstVariableValue<'tcx>) {
        self.inlined_probe_with_vid(vid)
    }

    /// An always-inlined variant of `probe_with_root_vid`, for very hot call sites.
    #[inline(always)]
    pub(crate) fn inlined_probe_with_vid(
        &mut self,
        vid: ty::ConstVid,
    ) -> (ty::ConstVid, ConstVariableValue<'tcx>) {
        let (id, value) = self.unification_table().inlined_probe_key_value(vid);
        (id.vid, value)
    }

    #[inline]
    fn unification_table(&mut self) -> super::UnificationTable<'_, 'tcx, ConstVidKey<'tcx>> {
        self.storage.unification_table.with_log(self.undo_log)
    }

    /// Returns a range of const variables created during the snapshot.
    pub(crate) fn vars_since_snapshot(
        &mut self,
        value_count: usize,
    ) -> (Range<ty::ConstVid>, Vec<ConstVariableOrigin>) {
        let range =
            ty::ConstVid::from_usize(value_count)..ty::ConstVid::from_usize(self.num_vars());
        (range.clone(), range.map(|index| self.var_origin(index)).collect())
    }
}

///////////////////////////////////////////////////////////////////////////

/// A newtyped [`ty::ConstVid`] that is used as the unification key
/// for [`ConstVariableStorage::unification_table`];
/// it carries a [`ConstVariableValue`] along with it.
#[derive(PartialEq, Copy, Clone, Debug)]
pub(crate) struct ConstVidKey<'tcx> {
    pub vid: ty::ConstVid,
    pub phantom: PhantomData<ty::Const<'tcx>>,
}

impl<'tcx> From<ty::ConstVid> for ConstVidKey<'tcx> {
    fn from(vid: ty::ConstVid) -> Self {
        ConstVidKey { vid, phantom: PhantomData }
    }
}

impl<'tcx> ut::UnifyKey for ConstVidKey<'tcx> {
    type Value = ConstVariableValue<'tcx>;
    #[inline]
    fn index(&self) -> u32 {
        self.vid.as_u32()
    }
    #[inline]
    fn from_index(i: u32) -> Self {
        ConstVidKey::from(ty::ConstVid::from_u32(i))
    }
    fn tag() -> &'static str {
        "ConstVidKey"
    }
    fn order_roots(a: Self, _: &Self::Value, b: Self, _: &Self::Value) -> Option<(Self, Self)> {
        if a.vid.as_u32() < b.vid.as_u32() { Some((a, b)) } else { Some((b, a)) }
    }
}

impl<'tcx> ut::UnifyValue for ConstVariableValue<'tcx> {
    type Error = ut::NoError;

    fn unify_values(&value1: &Self, &value2: &Self) -> Result<Self, Self::Error> {
        match (value1, value2) {
            (ConstVariableValue::Known { .. }, ConstVariableValue::Known { .. }) => {
                bug!("equating two const variables, both of which have known values")
            }

            // If one side is known, prefer that one.
            (ConstVariableValue::Known { .. }, ConstVariableValue::Unknown { .. }) => Ok(value1),
            (ConstVariableValue::Unknown { .. }, ConstVariableValue::Known { .. }) => Ok(value2),

            // If both sides are *unknown*, it hardly matters, does it?
            (
                ConstVariableValue::Unknown { origin, universe: universe1 },
                ConstVariableValue::Unknown { origin: _, universe: universe2 },
            ) => {
                // If we unify two unbound variables, ?T and ?U, then whatever
                // value they wind up taking (which must be the same value) must
                // be nameable by both universes. Therefore, the resulting
                // universe is the minimum of the two universes, because that is
                // the one which contains the fewest names in scope.
                let universe = cmp::min(universe1, universe2);
                Ok(ConstVariableValue::Unknown { origin, universe })
            }
        }
    }
}
