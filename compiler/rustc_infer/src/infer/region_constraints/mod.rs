//! See `README.md`.

use std::ops::Range;
use std::{cmp, fmt, iter, mem};

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::undo_log::UndoLogs;
use rustc_data_structures::unify as ut;
use rustc_index::IndexVec;
use rustc_macros::{TypeFoldable, TypeVisitable};
use rustc_middle::ty::{self, ReBound, ReStatic, ReVar, Region, RegionVid, Ty, TyCtxt};
use rustc_span::{Span, bug, span_bug};
use rustc_type_ir::TypeVisitableExt;
use tracing::{debug, instrument};

use self::CombineMapType::*;
use self::UndoLog::*;
use super::{RegionVariableOrigin, Rollback, SubregionOrigin};
use crate::infer::snapshot::undo_log::{InferCtxtUndoLogs, Snapshot};
use crate::infer::unify_key::{RegionVariableValue, RegionVidKey};

mod leak_check;

#[derive(Clone)]
pub enum RegionConstraintData<'tcx> {
    Legacy(LegacyRegionConstraintData<'tcx>),
    Solver(SolverRegionConstraintData<'tcx>),
}

impl<'tcx> RegionConstraintData<'tcx> {
    pub fn unwrap_legacy(&self) -> &LegacyRegionConstraintData<'tcx> {
        match self {
            Self::Legacy(legacy) => legacy,
            Self::Solver(_solver) => {
                bug!("Tried to access legacy constraints when abby is enabled")
            }
        }
    }

    pub fn unwrap_legacy_mut(&mut self) -> &mut LegacyRegionConstraintData<'tcx> {
        match self {
            Self::Legacy(legacy) => legacy,
            Self::Solver(_solver) => {
                bug!("Tried to access legacy constraints when abby is enabled")
            }
        }
    }

    pub fn unwrap_solver(&self) -> &SolverRegionConstraintData<'tcx> {
        match self {
            Self::Solver(solver) => solver,
            Self::Legacy(_legacy) => {
                bug!("Tried to access abby constraints when abby is not enabled")
            }
        }
    }

    pub fn unwrap_solver_mut(&mut self) -> &mut SolverRegionConstraintData<'tcx> {
        match self {
            Self::Solver(solver) => solver,
            Self::Legacy(_legacy) => {
                bug!("Tried to access abby constraints when abby is not enabled")
            }
        }
    }

    /// Ideally we can have a region outlives iterator. But the opaque
    /// can't have different hidden types.
    pub fn involves_placeholder(&self) -> bool {
        match self {
            Self::Legacy(legacy) => legacy.constraints.iter().any(|c| c.0.involves_placeholders()),
            Self::Solver(solver) => solver.iter_leafs().any(|c| {
                if let rustc_type_ir::region_constraint::LeafRegionConstraint::RegionOutlives(
                    r1,
                    r2,
                ) = c.leaf
                {
                    r1.is_placeholder() || r2.is_placeholder()
                } else {
                    false
                }
            }),
        }
    }
}

#[derive(Clone)]
pub struct RegionConstraintStorage<'tcx> {
    /// For each `RegionVid`, the corresponding `RegionVariableOrigin`.
    pub(super) var_infos: IndexVec<RegionVid, RegionVariableInfo<'tcx>>,

    pub(super) data: RegionConstraintData<'tcx>,

    /// For a given pair of regions (R1, R2), maps to a region R3 that
    /// is designated as their LUB (edges R1 <= R3 and R2 <= R3
    /// exist). This prevents us from making many such regions.
    lubs: CombineMap<'tcx>,

    /// For a given pair of regions (R1, R2), maps to a region R3 that
    /// is designated as their GLB (edges R3 <= R1 and R3 <= R2
    /// exist). This prevents us from making many such regions.
    glbs: CombineMap<'tcx>,

    /// When we add a R1 == R2 constraint, we currently add (a) edges
    /// R1 <= R2 and R2 <= R1 and (b) we unify the two regions in this
    /// table. You can then call `opportunistic_resolve_var` early
    /// which will map R1 and R2 to some common region (i.e., either
    /// R1 or R2). This is important when fulfillment, dropck and other such
    /// code is iterating to a fixed point, because otherwise we sometimes
    /// would wind up with a fresh stream of region variables that have been
    /// equated but appear distinct.
    pub(super) unification_table: ut::UnificationTableStorage<RegionVidKey<'tcx>>,

    /// a flag set to true when we perform any unifications; this is used
    /// to micro-optimize `take_and_reset_data`
    any_unifications: bool,
}

impl<'tcx> RegionConstraintStorage<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        let data = if tcx.assumptions_on_binders_any() {
            RegionConstraintData::Solver(Default::default())
        } else {
            RegionConstraintData::Legacy(Default::default())
        };

        RegionConstraintStorage {
            var_infos: Default::default(),
            data,
            lubs: Default::default(),
            glbs: Default::default(),
            unification_table: Default::default(),
            any_unifications: Default::default(),
        }
    }
}

pub struct RegionConstraintCollector<'a, 'tcx> {
    storage: &'a mut RegionConstraintStorage<'tcx>,
    undo_log: &'a mut InferCtxtUndoLogs<'tcx>,
}

pub type VarInfos<'tcx> = IndexVec<RegionVid, RegionVariableInfo<'tcx>>;

/// The full set of region constraints gathered up by the collector.
/// Describes constraints between the region variables and other
/// regions, as well as other conditions that must be verified, or
/// assumptions that can be made.
#[derive(Debug, Default, Clone)]
pub struct LegacyRegionConstraintData<'tcx> {
    /// Constraints of the form `A <= B`, where either `A` or `B` can
    /// be a region variable (or neither, as it happens).
    pub constraints: Vec<(Constraint<'tcx>, SubregionOrigin<'tcx>)>,

    /// A "verify" is something that we need to verify after inference
    /// is done, but which does not directly affect inference in any
    /// way.
    ///
    /// An example is a `A <= B` where neither `A` nor `B` are
    /// inference variables.
    pub verifys: Vec<Verify<'tcx>>,
}

pub type SolverRegionConstraint<'tcx> =
    rustc_type_ir::region_constraint::RegionConstraint<TyCtxt<'tcx>, Span>;

/// Leaf region constraint with additional info that we don't care in
/// deduplication and evaluation. But they're necessary for undo log
/// or leak check.
#[derive(Clone, Debug)]
pub struct SolverLeafRegionConstraint<'tcx> {
    // FIXME(-Zassumptions-on-binders): borrow rather than clone if it improves perf.
    pub leaf: rustc_type_ir::region_constraint::LeafRegionConstraint<TyCtxt<'tcx>>,
    pub visible_for_leak_check: ty::VisibleForLeakCheck,
    pub is_duplicate: bool,
    pub span: Span,
}

// Only used to name the tuple field. Enum is too verbose.
type IsDuplicate = bool;

#[derive(Clone, Debug)]
pub struct SolverRegionConstraintData<'tcx> {
    constraint: SolverRegionConstraint<'tcx>,
    // This is used to store info lost in deduplication.
    // The first field is the index to `and_constraint`.
    //
    // The motivation is to support snapshot-based leak check. To achieve that,
    // we need to know the `VisibleForLeakCheck` for each added leaf constraint
    // regardless of duplication.
    // We can't store the visibility directly in the region constraint,
    // since deduplication requires merging visibilities and merged visibilities
    // can't be restored in `probe/commit_if_ok` rollback. Besides, storing visibilities
    // in the region constraint would add so much boilerplate to region constraint
    // handling since we only have a few places that care about `VisibleForLeakCheck`.
    // We can't store the visibility on the undo log entry either since we don't
    // push entries if we're not in a snapshot.
    // So we have to use a separate list here to record visibilites.
    // `IsDuplicate` is necessary even if we don't have leak check. Otherwise
    // we can't decide whether to pop a leaf constraint when rolling back.
    // `IsDuplicate` can be put on the undo log entry but is stored here to avoid leaking
    // storage details out. This doesn't matter much.
    //
    // FIXME(-Zassumptions-on-binders): rework the storage to be a list of
    // `(RegionConstraint, VisibleForLeakCheck)` rather than one big combined
    // region constraint. That will clean all this up.
    // See project-assumptions-on-binders#60.
    leafs_not_deduplicated: Vec<(usize, ty::VisibleForLeakCheck, IsDuplicate)>,

    // FIXME(-Zassumptions-on-binders): We have to store verifys from `AliasTyOutlives`
    // somewhere as we want to avoid `Or` constraints under `min_coroutines`.
    // I'm not sure if we want this in the long term.
    pub(crate) verifys: Vec<Verify<'tcx>>,
}

impl<'tcx> Default for SolverRegionConstraintData<'tcx> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'tcx> SolverRegionConstraintData<'tcx> {
    pub(crate) fn new() -> Self {
        Self {
            constraint: SolverRegionConstraint::new_true(),
            leafs_not_deduplicated: Vec::new(),
            verifys: Vec::new(),
        }
    }

    pub(crate) fn get_constraint(&self) -> SolverRegionConstraint<'tcx> {
        self.constraint.clone()
    }

    #[instrument(level = "debug", skip(self))]
    pub(crate) fn overwrite(&mut self, constraint: SolverRegionConstraint<'tcx>) {
        self.constraint = constraint;
    }

    #[instrument(level = "debug", skip(self, span), ret)]
    pub(crate) fn add_leaf_constraint(
        &mut self,
        leaf_constraint: rustc_type_ir::region_constraint::LeafRegionConstraint<TyCtxt<'tcx>>,
        vis: ty::VisibleForLeakCheck,
        span: Span,
    ) -> Option<usize> {
        let prev_len = self.constraint.and_constraint.len();
        let leaf_index = self.constraint.and_constraint.add(leaf_constraint, span);
        let is_duplicate = self.constraint.and_constraint.len() == prev_len;
        leaf_index.map(|leaf_index| {
            self.leafs_not_deduplicated.push((leaf_index, vis, is_duplicate));
            self.leafs_not_deduplicated.len() - 1
        })
    }

    pub(crate) fn pop_leaf_constraint(&mut self) {
        let (deduplicated_index, _vis, is_duplicate) = self.leafs_not_deduplicated.pop().unwrap();
        if !is_duplicate {
            self.constraint.and_constraint.pop().unwrap();
            assert_eq!(self.constraint.and_constraint.len(), deduplicated_index);
        }
    }

    pub(crate) fn get_leaf(&self, index: usize) -> Option<SolverLeafRegionConstraint<'tcx>> {
        self.leafs_not_deduplicated.get(index).map(
            |&(deduplicated_index, visible_for_leak_check, is_duplicate)| {
                let (leaf, span) = &self.constraint.and_constraint[deduplicated_index];
                SolverLeafRegionConstraint {
                    leaf: leaf.clone(),
                    visible_for_leak_check,
                    is_duplicate,
                    span: *span,
                }
            },
        )
    }

    pub(crate) fn iter_leafs(&self) -> impl Iterator<Item = SolverLeafRegionConstraint<'tcx>> {
        self.leafs_not_deduplicated.iter().map(
            |&(deduplicated_index, visible_for_leak_check, is_duplicate)| {
                let (leaf, span) = &self.constraint.and_constraint[deduplicated_index];
                SolverLeafRegionConstraint {
                    leaf: leaf.clone(),
                    visible_for_leak_check,
                    is_duplicate,
                    span: *span,
                }
            },
        )
    }

    pub(crate) fn leafs_len(&self) -> usize {
        self.leafs_not_deduplicated.len()
    }
}

/// Represents a constraint that influences the inference process.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ConstraintKind {
    /// A region variable is a subregion of another.
    VarSubVar,

    /// A concrete region is a subregion of region variable.
    RegSubVar,

    /// A region variable is a subregion of a concrete region. This does not
    /// directly affect inference, but instead is checked after
    /// inference is complete.
    VarSubReg,

    /// A constraint where neither side is a variable. This does not
    /// directly affect inference, but instead is checked after
    /// inference is complete.
    RegSubReg,

    /// A region variable is equal to another.
    VarEqVar,

    /// A region variable is equal to a concrete region. This does not
    /// directly affect inference, but instead is checked after
    /// inference is complete.
    VarEqReg,

    /// An equality constraint where neither side is a variable. This does not
    /// directly affect inference, but instead is checked after
    /// inference is complete.
    RegEqReg,
}

/// Represents a constraint that influences the inference process.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Constraint<'tcx> {
    pub kind: ConstraintKind,
    // If `kind` is `VarSubVar`, `VarSubReg`, `VarEqVar` or `VarEqReg`, this must be a `ReVar`.
    pub sub: Region<'tcx>,
    // If `kind` is `VarSubVar`, `RegSubVar` or `VarEqVar`, this must be a `ReVar`.
    pub sup: Region<'tcx>,
    pub visible_for_leak_check: ty::VisibleForLeakCheck,
}

impl Constraint<'_> {
    pub fn involves_placeholders(&self) -> bool {
        self.sub.is_placeholder() || self.sup.is_placeholder()
    }

    pub fn iter_outlives(self) -> impl Iterator<Item = Self> {
        let Constraint { kind, sub, sup, visible_for_leak_check } = self;

        match kind {
            ConstraintKind::VarSubVar
            | ConstraintKind::RegSubVar
            | ConstraintKind::VarSubReg
            | ConstraintKind::RegSubReg => iter::once(self).chain(None),

            ConstraintKind::VarEqVar => iter::once(Constraint {
                kind: ConstraintKind::VarSubVar,
                sub,
                sup,
                visible_for_leak_check,
            })
            .chain(Some(Constraint {
                kind: ConstraintKind::VarSubVar,
                sub: sup,
                sup: sub,
                visible_for_leak_check,
            })),
            ConstraintKind::VarEqReg => iter::once(Constraint {
                kind: ConstraintKind::VarSubReg,
                sub,
                sup,
                visible_for_leak_check,
            })
            .chain(Some(Constraint {
                kind: ConstraintKind::RegSubVar,
                sub: sup,
                sup: sub,
                visible_for_leak_check,
            })),
            ConstraintKind::RegEqReg => iter::once(Constraint {
                kind: ConstraintKind::RegSubReg,
                sub,
                sup,
                visible_for_leak_check,
            })
            .chain(Some(Constraint {
                kind: ConstraintKind::RegSubReg,
                sub: sup,
                sup: sub,
                visible_for_leak_check,
            })),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Verify<'tcx> {
    pub kind: GenericKind<'tcx>,
    pub origin: SubregionOrigin<'tcx>,
    pub region: Region<'tcx>,
    pub bound: VerifyBound<'tcx>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, TypeFoldable, TypeVisitable)]
pub enum GenericKind<'tcx> {
    Param(ty::ParamTy),
    Placeholder(ty::PlaceholderType<'tcx>),
    // FIXME: we expect this alias to be rigid in the next solver.
    // But we can't assert that in construction since this enum is public.
    Alias(ty::AliasTy<'tcx>),
}

/// Describes the things that some `GenericKind` value `G` is known to
/// outlive. Each variant of `VerifyBound` can be thought of as a
/// function:
/// ```ignore (pseudo-rust)
/// fn(min: Region) -> bool { .. }
/// ```
/// where `true` means that the region `min` meets that `G: min`.
/// (False means nothing.)
///
/// So, for example, if we have the type `T` and we have in scope that
/// `T: 'a` and `T: 'b`, then the verify bound might be:
/// ```ignore (pseudo-rust)
/// fn(min: Region) -> bool {
///    ('a: min) || ('b: min)
/// }
/// ```
/// This is described with an `AnyRegion('a, 'b)` node.
#[derive(Debug, Clone, TypeFoldable, TypeVisitable)]
pub enum VerifyBound<'tcx> {
    /// See [`VerifyIfEq`] docs
    IfEq(ty::Binder<'tcx, VerifyIfEq<'tcx>>),

    /// Given a region `R`, expands to the function:
    ///
    /// ```ignore (pseudo-rust)
    /// fn(min) -> bool {
    ///     R: min
    /// }
    /// ```
    ///
    /// This is used when we can establish that `G: R` -- therefore,
    /// if `R: min`, then by transitivity `G: min`.
    OutlivedBy(Region<'tcx>),

    /// Given a region `R`, true if it is `'empty`.
    IsEmpty,

    /// Given a set of bounds `B`, expands to the function:
    ///
    /// ```ignore (pseudo-rust)
    /// fn(min) -> bool {
    ///     exists (b in B) { b(min) }
    /// }
    /// ```
    ///
    /// In other words, if we meet some bound in `B`, that suffices.
    /// This is used when all the bounds in `B` are known to apply to `G`.
    AnyBound(Vec<VerifyBound<'tcx>>),

    /// Given a set of bounds `B`, expands to the function:
    ///
    /// ```ignore (pseudo-rust)
    /// fn(min) -> bool {
    ///     forall (b in B) { b(min) }
    /// }
    /// ```
    ///
    /// In other words, if we meet *all* bounds in `B`, that suffices.
    /// This is used when *some* bound in `B` is known to suffice, but
    /// we don't know which.
    AllBounds(Vec<VerifyBound<'tcx>>),
}

/// This is a "conditional bound" that checks the result of inference
/// and supplies a bound if it ended up being relevant. It's used in situations
/// like this:
///
/// ```rust,ignore (pseudo-Rust)
/// fn foo<'a, 'b, T: SomeTrait<'a>>
/// where
///    <T as SomeTrait<'a>>::Item: 'b
/// ```
///
/// If we have an obligation like `<T as SomeTrait<'?x>>::Item: 'c`, then
/// we don't know yet whether it suffices to show that `'b: 'c`. If `'?x` winds
/// up being equal to `'a`, then the where-clauses on function applies, and
/// in that case we can show `'b: 'c`. But if `'?x` winds up being something
/// else, the bound isn't relevant.
///
/// In the [`VerifyBound`], this struct is enclosed in `Binder` to account
/// for cases like
///
/// ```rust,ignore (pseudo-Rust)
/// where for<'a> <T as SomeTrait<'a>::Item: 'a
/// ```
///
/// The idea is that we have to find some instantiation of `'a` that can
/// make `<T as SomeTrait<'a>>::Item` equal to the final value of `G`,
/// the generic we are checking.
///
/// ```ignore (pseudo-rust)
/// fn(min) -> bool {
///     exists<'a> {
///         if G == K {
///             B(min)
///         } else {
///             false
///         }
///     }
/// }
/// ```
#[derive(Debug, Copy, Clone, TypeFoldable, TypeVisitable)]
pub struct VerifyIfEq<'tcx> {
    /// Type which must match the generic `G`
    pub ty: Ty<'tcx>,

    /// Bound that applies if `ty` is equal.
    pub bound: Region<'tcx>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub(crate) struct TwoRegions<'tcx> {
    a: Region<'tcx>,
    b: Region<'tcx>,
}

#[derive(Clone, PartialEq)]
pub(crate) enum UndoLog<'tcx> {
    /// We added `RegionVid`.
    AddVar(RegionVid),

    /// We added the given `constraint`.
    AddConstraint(usize),

    /// We added the given `verify`.
    AddVerify(usize),

    /// We added a GLB/LUB "combination variable".
    AddCombination(CombineMapType, TwoRegions<'tcx>),

    /// Overwrite the `-Zassumptions-on-binders` storage
    OverwriteSolverRegionConstraint { old_constraint: Box<SolverRegionConstraint<'tcx>> },

    /// We added the given leaf solver constraint.
    AddSolverLeafRegionConstraint(usize),
}

#[derive(Copy, Clone, PartialEq)]
pub(crate) enum CombineMapType {
    Lub,
    Glb,
}

type CombineMap<'tcx> = FxHashMap<TwoRegions<'tcx>, RegionVid>;

#[derive(Debug, Clone, Copy)]
pub struct RegionVariableInfo<'tcx> {
    pub origin: RegionVariableOrigin<'tcx>,
    // FIXME: This is only necessary for `fn take_and_reset_data` and
    // `lexical_region_resolve`. We should rework `lexical_region_resolve`
    // in the near/medium future anyways and could move the unverse info
    // for `fn take_and_reset_data` into a separate table which is
    // only populated when needed.
    //
    // For both of these cases it is fine that this can diverge from the
    // actual universe of the variable, which is directly stored in the
    // unification table for unknown region variables. At some point we could
    // stop emitting bidirectional outlives constraints if equate succeeds.
    // This would be currently unsound as it would cause us to drop the universe
    // changes in `lexical_region_resolve`.
    pub universe: ty::UniverseIndex,
}

pub(crate) struct RegionSnapshot {
    any_unifications: bool,
}

impl<'tcx> RegionConstraintStorage<'tcx> {
    #[inline]
    pub(crate) fn with_log<'a>(
        &'a mut self,
        undo_log: &'a mut InferCtxtUndoLogs<'tcx>,
    ) -> RegionConstraintCollector<'a, 'tcx> {
        RegionConstraintCollector { storage: self, undo_log }
    }
}

impl<'tcx> RegionConstraintCollector<'_, 'tcx> {
    pub fn num_region_vars(&self) -> usize {
        self.storage.var_infos.len()
    }

    /// Takes (and clears) the current set of constraints. Note that
    /// the set of variables remains intact, but all relationships
    /// between them are reset. This is used during NLL checking to
    /// grab the set of constraints that arose from a particular
    /// operation.
    ///
    /// We don't want to leak relationships between variables between
    /// points because just because (say) `r1 == r2` was true at some
    /// point P in the graph doesn't imply that it will be true at
    /// some other point Q, in NLL.
    ///
    /// Not legal during a snapshot.
    pub fn take_and_reset_data(&mut self) -> LegacyRegionConstraintData<'tcx> {
        assert!(!UndoLogs::<UndoLog<'_>>::in_snapshot(&self.undo_log));

        // If you add a new field to `RegionConstraintCollector`, you
        // should think carefully about whether it needs to be cleared
        // or updated in some way.
        let RegionConstraintStorage {
            var_infos: _,
            data,
            lubs,
            glbs,
            unification_table: _,
            any_unifications,
        } = self.storage;

        let legacy_data = match data {
            RegionConstraintData::Legacy(legacy) => mem::take(legacy),
            RegionConstraintData::Solver(_solver) => {
                // FIXME(-Zassumptions-on-binders): Handle solver_data
                LegacyRegionConstraintData::default()
            }
        };

        // Clear the tables of (lubs, glbs), so that we will create
        // fresh regions if we do a LUB operation. As it happens,
        // LUB/GLB are not performed by the MIR type-checker, which is
        // the one that uses this method, but it's good to be correct.
        lubs.clear();
        glbs.clear();

        // Clear all unifications and recreate the variables a "now
        // un-unified" state. Note that when we unify `a` and `b`, we
        // also insert `a <= b` and a `b <= a` edges, so the
        // `LegacyRegionConstraintData` contains the relationship here.
        if *any_unifications {
            *any_unifications = false;
            // Manually inlined `self.unification_table_mut()` as `self` is used in the closure.
            ut::UnificationTable::with_log(&mut self.storage.unification_table, &mut self.undo_log)
                .reset_unifications(|key| RegionVariableValue::Unknown {
                    universe: self.storage.var_infos[key.vid].universe,
                });
        }

        legacy_data
    }

    pub fn data(&self) -> &RegionConstraintData<'tcx> {
        &self.storage.data
    }

    pub fn legacy_data(&self) -> &LegacyRegionConstraintData<'tcx> {
        &self.data().unwrap_legacy()
    }

    pub fn solver_data(&self) -> &SolverRegionConstraintData<'tcx> {
        &self.data().unwrap_solver()
    }

    pub fn take_and_reset_solver_data(&mut self) -> SolverRegionConstraint<'tcx> {
        assert!(!UndoLogs::<UndoLog<'_>>::in_snapshot(&self.undo_log));
        self.storage.data.unwrap_solver_mut().leafs_not_deduplicated.clear();
        mem::take(self.storage.data.unwrap_solver_mut()).constraint
    }

    pub fn overwrite_solver_constraint(&mut self, constraint: SolverRegionConstraint<'tcx>) {
        assert!(
            !constraint.has_escaping_bound_vars(),
            "solver region constraint has escaping bound vars, which is indicative of a bug in how constraints are handled: {constraint:?}",
        );

        let old_constraint = self.solver_data().get_constraint();
        self.storage.data.unwrap_solver_mut().overwrite(constraint);
        self.undo_log
            .push(OverwriteSolverRegionConstraint { old_constraint: Box::new(old_constraint) });
    }

    pub fn register_solver_constraint(
        &mut self,
        constraint: SolverRegionConstraint<'tcx>,
        vis: ty::VisibleForLeakCheck,
    ) {
        assert!(
            !constraint.has_escaping_bound_vars(),
            "solver region constraint has escaping bound vars, which is indicative of a bug in how constraints are handled: {constraint:?}",
        );

        if constraint.or_constraint.is_true() {
            for (leaf, span) in constraint.and_constraint.into_iter() {
                debug!(
                    "RegionConstraintCollector: add_solver_leaf_region_constraint({:?}, {:?})",
                    leaf, vis
                );
                if let Some(index) =
                    self.storage.data.unwrap_solver_mut().add_leaf_constraint(leaf, vis, span)
                {
                    self.undo_log.push(AddSolverLeafRegionConstraint(index));
                }
            }
        } else {
            // FIXME(-Zassumptions-on-binders): We should assert that the overwrite log is not used
            // under `min_coroutine`.
            let old_constraint = self.solver_data().get_constraint();
            let new_constraint = rustc_type_ir::region_constraint::RegionConstraint::build_and(
                old_constraint.clone(),
                constraint,
            );

            // FIXME(-Zassumptions-on-binders): This is pretty bad for perf, we don't make incremental
            // changes to the region constraints, instead we just rewrite the entire thing every time
            // and store the old version.
            self.undo_log
                .push(OverwriteSolverRegionConstraint { old_constraint: Box::new(old_constraint) });
            self.storage.data.unwrap_solver_mut().overwrite(new_constraint);
        }
    }

    pub(super) fn start_snapshot(&self) -> RegionSnapshot {
        debug!("RegionConstraintCollector: start_snapshot");
        RegionSnapshot { any_unifications: self.storage.any_unifications }
    }

    pub(super) fn rollback_to(&mut self, snapshot: RegionSnapshot) {
        debug!("RegionConstraintCollector: rollback_to({:?})", snapshot);
        self.storage.any_unifications = snapshot.any_unifications;
    }

    pub(super) fn new_region_var(
        &mut self,
        universe: ty::UniverseIndex,
        origin: RegionVariableOrigin<'tcx>,
    ) -> RegionVid {
        let vid = self.storage.var_infos.push(RegionVariableInfo { origin, universe });

        let u_vid = self.unification_table_mut().new_key(RegionVariableValue::Unknown { universe });
        assert_eq!(vid, u_vid.vid);
        self.undo_log.push(AddVar(vid));
        debug!("created new region variable {:?} in {:?} with origin {:?}", vid, universe, origin);
        vid
    }

    /// Returns the origin for the given variable.
    pub(super) fn var_origin(&self, vid: RegionVid) -> RegionVariableOrigin<'tcx> {
        self.storage.var_infos[vid].origin
    }

    fn add_constraint(&mut self, constraint: Constraint<'tcx>, origin: SubregionOrigin<'tcx>) {
        // cannot add constraints once regions are resolved
        debug!("RegionConstraintCollector: add_constraint({:?})", constraint);

        let index = self.legacy_data().constraints.len();
        self.storage.data.unwrap_legacy_mut().constraints.push((constraint, origin));
        self.undo_log.push(AddConstraint(index));
    }

    fn add_verify(&mut self, verify: Verify<'tcx>) {
        // cannot add verifys once regions are resolved
        debug!("RegionConstraintCollector: add_verify({:?})", verify);

        // skip no-op cases known to be satisfied
        if let VerifyBound::AllBounds(ref bs) = verify.bound
            && bs.is_empty()
        {
            return;
        }

        match &mut self.storage.data {
            RegionConstraintData::Solver(solver_data) => {
                let index = solver_data.verifys.len();
                solver_data.verifys.push(verify);
                self.undo_log.push(AddVerify(index));
            }
            RegionConstraintData::Legacy(legacy_data) => {
                let index = legacy_data.verifys.len();
                legacy_data.verifys.push(verify);
                self.undo_log.push(AddVerify(index));
            }
        }
    }

    pub(super) fn make_eqregion(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        a: Region<'tcx>,
        b: Region<'tcx>,
        visible_for_leak_check: ty::VisibleForLeakCheck,
    ) {
        match self.storage.data {
            RegionConstraintData::Solver(_) => {
                self.make_eqregion_solver(origin, a, b, visible_for_leak_check)
            }
            RegionConstraintData::Legacy(_) => {
                self.make_eqregion_legacy(origin, a, b, visible_for_leak_check)
            }
        }
    }

    fn make_eqregion_legacy(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        a: Region<'tcx>,
        b: Region<'tcx>,
        visible_for_leak_check: ty::VisibleForLeakCheck,
    ) {
        if a != b {
            // FIXME: We could only emit constraints if `unify_var_{var, value}` fails when
            // equating region vars.
            match (a.kind(), b.kind(), a, b) {
                (ReBound(..), _, _, _) | (_, ReBound(..), _, _) => {
                    span_bug!(origin.span(), "cannot relate bound region: {:?} == {:?}", a, b);
                }
                (ReVar(a_vid), ReVar(b_vid), _, _) => {
                    self.add_constraint(
                        Constraint {
                            kind: ConstraintKind::VarEqVar,
                            sub: a,
                            sup: b,
                            visible_for_leak_check,
                        },
                        origin,
                    );
                    debug!("make_eqregion: unifying {:?} with {:?}", a_vid, b_vid);
                    if self.unification_table_mut().unify_var_var(a_vid, b_vid).is_ok() {
                        self.storage.any_unifications = true;
                    }
                }
                (ReVar(vid), _, var, reg) | (_, ReVar(vid), reg, var) => {
                    if reg.is_static() {
                        // all regions are subregions of static, so don't go bidirectional here
                        self.add_constraint(
                            Constraint {
                                kind: ConstraintKind::RegSubVar,
                                sub: reg,
                                sup: var,
                                visible_for_leak_check,
                            },
                            origin,
                        );
                    } else {
                        self.add_constraint(
                            Constraint {
                                kind: ConstraintKind::VarEqReg,
                                sub: var,
                                sup: reg,
                                visible_for_leak_check,
                            },
                            origin,
                        );
                    }
                    debug!("make_eqregion: unifying {:?} with {:?}", vid, reg);
                    if self
                        .unification_table_mut()
                        .unify_var_value(vid, RegionVariableValue::Known { value: reg })
                        .is_ok()
                    {
                        self.storage.any_unifications = true;
                    };
                }
                (ReStatic, _, st, reg) | (_, ReStatic, reg, st) => {
                    // all regions are subregions of static, so don't go bidirectional here
                    self.add_constraint(
                        Constraint {
                            kind: ConstraintKind::RegSubReg,
                            sub: st,
                            sup: reg,
                            visible_for_leak_check,
                        },
                        origin,
                    );
                }
                _ => {
                    self.add_constraint(
                        Constraint {
                            kind: ConstraintKind::RegEqReg,
                            sub: a,
                            sup: b,
                            visible_for_leak_check,
                        },
                        origin,
                    );
                }
            }
        }
    }

    pub(super) fn make_eqregion_solver(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        a: Region<'tcx>,
        b: Region<'tcx>,
        visible_for_leak_check: ty::VisibleForLeakCheck,
    ) {
        debug!("unify_eqregion: unifying {:?} with {:?}", a, b);
        if a != b {
            // FIXME(-Zassumptions-on-binders): we should use the `RegionEq` leaf variant under
            // `min_coroutines`. See project-assumptions-on-binders#40.
            self.register_solver_constraint(
                SolverRegionConstraint::new_leaf(
                    rustc_type_ir::region_constraint::LeafRegionConstraint::RegionOutlives(a, b),
                    origin.span(),
                ),
                visible_for_leak_check,
            );
            self.register_solver_constraint(
                SolverRegionConstraint::new_leaf(
                    rustc_type_ir::region_constraint::LeafRegionConstraint::RegionOutlives(b, a),
                    origin.span(),
                ),
                visible_for_leak_check,
            );

            match (a.kind(), b.kind(), a, b) {
                (ReBound(..), _, _, _) | (_, ReBound(..), _, _) => {
                    span_bug!(origin.span(), "cannot relate bound region: {:?} == {:?}", a, b);
                }
                (ReVar(a_vid), ReVar(b_vid), _, _) => {
                    if self.unification_table_mut().unify_var_var(a_vid, b_vid).is_ok() {
                        self.storage.any_unifications = true;
                    }
                }
                (ReVar(vid), _, _var, reg) | (_, ReVar(vid), reg, _var) => {
                    if self
                        .unification_table_mut()
                        .unify_var_value(vid, RegionVariableValue::Known { value: reg })
                        .is_ok()
                    {
                        self.storage.any_unifications = true;
                    };
                }
                _ => {}
            }
        }
    }

    #[instrument(skip(self, origin), level = "debug")]
    pub(super) fn make_subregion(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        sub: Region<'tcx>,
        sup: Region<'tcx>,
        visible_for_leak_check: ty::VisibleForLeakCheck,
    ) {
        match self.storage.data {
            RegionConstraintData::Solver(_) => {
                self.make_subregion_solver(origin, sub, sup, visible_for_leak_check)
            }
            RegionConstraintData::Legacy(_) => {
                self.make_subregion_legacy(origin, sub, sup, visible_for_leak_check)
            }
        }
    }

    fn make_subregion_legacy(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        sub: Region<'tcx>,
        sup: Region<'tcx>,
        visible_for_leak_check: ty::VisibleForLeakCheck,
    ) {
        // cannot add constraints once regions are resolved
        debug!("origin = {:#?}", origin);

        match (sub.kind(), sup.kind()) {
            (ReBound(..), _) | (_, ReBound(..)) => {
                span_bug!(origin.span(), "cannot relate bound region: {:?} <= {:?}", sub, sup);
            }
            (_, ReStatic) => {
                // all regions are subregions of static, so we can ignore this
            }
            (ReVar(sub_id), ReVar(sup_id)) => {
                if sub_id != sup_id {
                    self.add_constraint(
                        Constraint {
                            kind: ConstraintKind::VarSubVar,
                            sub,
                            sup,
                            visible_for_leak_check,
                        },
                        origin,
                    );
                }
            }
            (_, ReVar(_)) => self.add_constraint(
                Constraint { kind: ConstraintKind::RegSubVar, sub, sup, visible_for_leak_check },
                origin,
            ),
            (ReVar(_), _) => self.add_constraint(
                Constraint { kind: ConstraintKind::VarSubReg, sub, sup, visible_for_leak_check },
                origin,
            ),
            _ => {
                if sub != sup {
                    self.add_constraint(
                        Constraint {
                            kind: ConstraintKind::RegSubReg,
                            sub,
                            sup,
                            visible_for_leak_check,
                        },
                        origin,
                    )
                }
            }
        }
    }

    fn make_subregion_solver(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        sub: Region<'tcx>,
        sup: Region<'tcx>,
        visible_for_leak_check: ty::VisibleForLeakCheck,
    ) {
        self.register_solver_constraint(
            SolverRegionConstraint::new_leaf(
                rustc_type_ir::region_constraint::LeafRegionConstraint::RegionOutlives(sup, sub),
                origin.span(),
            ),
            visible_for_leak_check,
        );
    }

    pub(super) fn verify_generic_bound(
        &mut self,
        origin: SubregionOrigin<'tcx>,
        kind: GenericKind<'tcx>,
        sub: Region<'tcx>,
        bound: VerifyBound<'tcx>,
    ) {
        self.add_verify(Verify { kind, origin, region: sub, bound });
    }

    pub(super) fn lub_regions(
        &mut self,
        tcx: TyCtxt<'tcx>,
        origin: SubregionOrigin<'tcx>,
        a: Region<'tcx>,
        b: Region<'tcx>,
    ) -> Region<'tcx> {
        // cannot add constraints once regions are resolved
        debug!("RegionConstraintCollector: lub_regions({:?}, {:?})", a, b);
        if a.is_static() || b.is_static() {
            a // nothing lives longer than static
        } else if a == b {
            a // LUB(a,a) = a
        } else {
            self.combine_vars(tcx, Lub, a, b, origin)
        }
    }

    pub(super) fn glb_regions(
        &mut self,
        tcx: TyCtxt<'tcx>,
        origin: SubregionOrigin<'tcx>,
        a: Region<'tcx>,
        b: Region<'tcx>,
    ) -> Region<'tcx> {
        // cannot add constraints once regions are resolved
        debug!("RegionConstraintCollector: glb_regions({:?}, {:?})", a, b);
        if a.is_static() {
            b // static lives longer than everything else
        } else if b.is_static() {
            a // static lives longer than everything else
        } else if a == b {
            a // GLB(a,a) = a
        } else {
            self.combine_vars(tcx, Glb, a, b, origin)
        }
    }

    /// Resolves a region var to its value in the unification table, if it exists.
    /// Otherwise, it is resolved to the root `ReVar` in the table.
    pub fn shallow_resolve_region_var(
        &mut self,
        tcx: TyCtxt<'tcx>,
        vid: ty::RegionVid,
    ) -> ty::Region<'tcx> {
        let mut ut = self.unification_table_mut();
        let root_vid = ut.find(vid).vid;
        match ut.probe_value(root_vid) {
            RegionVariableValue::Known { value } => value,
            RegionVariableValue::Unknown { .. } => ty::Region::new_var(tcx, root_vid),
        }
    }

    pub fn try_resolve_region_var(
        &mut self,
        vid: ty::RegionVid,
    ) -> Result<ty::Region<'tcx>, ty::UniverseIndex> {
        match self.unification_table_mut().probe_value(vid) {
            RegionVariableValue::Known { value } => Ok(value),
            RegionVariableValue::Unknown { universe } => Err(universe),
        }
    }

    fn combine_map(&mut self, t: CombineMapType) -> &mut CombineMap<'tcx> {
        match t {
            Glb => &mut self.storage.glbs,
            Lub => &mut self.storage.lubs,
        }
    }

    fn combine_vars(
        &mut self,
        tcx: TyCtxt<'tcx>,
        t: CombineMapType,
        a: Region<'tcx>,
        b: Region<'tcx>,
        origin: SubregionOrigin<'tcx>,
    ) -> Region<'tcx> {
        let vars = TwoRegions { a, b };
        if let Some(&c) = self.combine_map(t).get(&vars) {
            return ty::Region::new_var(tcx, c);
        }
        let a_universe = self.universe(a);
        let b_universe = self.universe(b);
        let c_universe = cmp::max(a_universe, b_universe);
        let c = self.new_region_var(c_universe, RegionVariableOrigin::Misc(origin.span()));
        self.combine_map(t).insert(vars, c);
        self.undo_log.push(AddCombination(t, vars));
        let new_r = ty::Region::new_var(tcx, c);
        for old_r in [a, b] {
            match t {
                Glb => {
                    self.make_subregion(origin.clone(), new_r, old_r, ty::VisibleForLeakCheck::Yes)
                }
                Lub => {
                    self.make_subregion(origin.clone(), old_r, new_r, ty::VisibleForLeakCheck::Yes)
                }
            }
        }
        debug!("combine_vars() c={:?}", c);
        new_r
    }

    pub fn universe(&mut self, region: Region<'tcx>) -> ty::UniverseIndex {
        match region.kind() {
            ty::ReStatic
            | ty::ReErased
            | ty::ReLateParam(..)
            | ty::ReEarlyParam(..)
            | ty::ReError(_) => ty::UniverseIndex::ROOT,
            ty::RePlaceholder(placeholder) => placeholder.universe,
            ty::ReVar(vid) => match self.try_resolve_region_var(vid) {
                Ok(value) => self.universe(value),
                Err(universe) => universe,
            },
            ty::ReBound(..) => bug!("universe(): encountered bound region {:?}", region),
        }
    }

    pub fn vars_since_snapshot<'a>(
        &'a self,
        value_count: usize,
    ) -> (Range<RegionVid>, Vec<RegionVariableOrigin<'tcx>>) {
        let range =
            RegionVid::from(value_count)..RegionVid::from(self.storage.unification_table.len());
        (
            range.clone(),
            (range.start..range.end).map(|index| self.storage.var_infos[index].origin).collect(),
        )
    }

    /// See `InferCtxt::region_constraints_added_in_snapshot`.
    pub fn region_constraints_added_in_snapshot(&self, mark: &Snapshot<'tcx>) -> bool {
        self.undo_log
            .region_constraints_in_snapshot(mark)
            .any(|elt| matches!(elt, &AddConstraint(_)))
    }

    #[inline]
    fn unification_table_mut(&mut self) -> super::UnificationTable<'_, 'tcx, RegionVidKey<'tcx>> {
        ut::UnificationTable::with_log(&mut self.storage.unification_table, self.undo_log)
    }
}

impl fmt::Debug for RegionSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RegionSnapshot")
    }
}

impl<'tcx> fmt::Debug for GenericKind<'tcx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            GenericKind::Param(ref p) => write!(f, "{p:?}"),
            GenericKind::Placeholder(ref p) => write!(f, "{p:?}"),
            GenericKind::Alias(ref p) => write!(f, "{p:?}"),
        }
    }
}

impl<'tcx> fmt::Display for GenericKind<'tcx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            GenericKind::Param(ref p) => write!(f, "{p}"),
            GenericKind::Placeholder(ref p) => write!(f, "{p}"),
            GenericKind::Alias(ref p) => write!(f, "{p}"),
        }
    }
}

impl<'tcx> GenericKind<'tcx> {
    pub fn to_ty(&self, tcx: TyCtxt<'tcx>) -> Ty<'tcx> {
        match *self {
            GenericKind::Param(ref p) => p.to_ty(tcx),
            GenericKind::Placeholder(ref p) => Ty::new_placeholder(tcx, *p),
            GenericKind::Alias(ref p) => p.to_ty(tcx, ty::IsRigid::yes_if_next_solver(tcx)),
        }
    }
}

impl<'tcx> VerifyBound<'tcx> {
    pub fn must_hold(&self) -> bool {
        match self {
            VerifyBound::IfEq(..) => false,
            VerifyBound::OutlivedBy(re) => re.is_static(),
            VerifyBound::IsEmpty => false,
            VerifyBound::AnyBound(bs) => bs.iter().any(|b| b.must_hold()),
            VerifyBound::AllBounds(bs) => bs.iter().all(|b| b.must_hold()),
        }
    }

    pub fn cannot_hold(&self) -> bool {
        match self {
            VerifyBound::IfEq(..) => false,
            VerifyBound::IsEmpty => false,
            VerifyBound::OutlivedBy(_) => false,
            VerifyBound::AnyBound(bs) => bs.iter().all(|b| b.cannot_hold()),
            VerifyBound::AllBounds(bs) => bs.iter().any(|b| b.cannot_hold()),
        }
    }

    pub fn or(self, vb: VerifyBound<'tcx>) -> VerifyBound<'tcx> {
        if self.must_hold() || vb.cannot_hold() {
            self
        } else if self.cannot_hold() || vb.must_hold() {
            vb
        } else {
            VerifyBound::AnyBound(vec![self, vb])
        }
    }
}

impl<'tcx> LegacyRegionConstraintData<'tcx> {
    /// Returns `true` if this region constraint data contains no constraints, and `false`
    /// otherwise.
    pub fn is_empty(&self) -> bool {
        let LegacyRegionConstraintData { constraints, verifys } = self;
        constraints.is_empty() && verifys.is_empty()
    }
}

impl<'tcx> Rollback<UndoLog<'tcx>> for RegionConstraintStorage<'tcx> {
    fn reverse(&mut self, undo: UndoLog<'tcx>) {
        match undo {
            AddVar(vid) => {
                self.var_infos.pop().unwrap();
                assert_eq!(self.var_infos.len(), vid.index());
            }
            AddConstraint(index) => {
                self.data.unwrap_legacy_mut().constraints.pop().unwrap();
                assert_eq!(self.data.unwrap_legacy().constraints.len(), index);
            }
            AddVerify(index) => {
                self.data.unwrap_legacy_mut().verifys.pop();
                assert_eq!(self.data.unwrap_legacy().verifys.len(), index);
            }
            AddCombination(Glb, ref regions) => {
                self.glbs.remove(regions);
            }
            AddCombination(Lub, ref regions) => {
                self.lubs.remove(regions);
            }
            OverwriteSolverRegionConstraint { old_constraint } => {
                self.data.unwrap_solver_mut().overwrite(*old_constraint);
            }
            AddSolverLeafRegionConstraint(index) => {
                self.data.unwrap_solver_mut().pop_leaf_constraint();
                assert_eq!(self.data.unwrap_solver().leafs_len(), index);
            }
        }
    }
}
