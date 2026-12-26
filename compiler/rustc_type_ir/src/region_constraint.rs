//! The bulk of the logic for implementing `-Zassumptions-on-binders`
use std::ops::Deref;

use derive_where::derive_where;
use indexmap::IndexSet;
#[cfg(feature = "nightly")]
use rustc_data_structures::transitive_relation::{TransitiveRelation, TransitiveRelationBuilder};
#[cfg(feature = "nightly")]
use rustc_macros::StableHash_NoContext;
use rustc_type_ir_macros::{GenericTypeVisitable, TypeFoldable_Generic, TypeVisitable_Generic};
use tracing::{debug, instrument};

use crate::region_constraint::LeafRegionConstraint::AliasTyOutlivesViaEnv;
use crate::{BoundTyKind, Const};

// Workaround for TransitiveRelation being in rustc_data_structures which isn't accessible on stable
#[cfg(not(feature = "nightly"))]
#[derive(Default, Clone, Debug)]
pub struct TransitiveRelation<T>(T);
#[cfg(not(feature = "nightly"))]
impl<T> TransitiveRelation<T> {
    pub fn reachable_from(&self, _data: T) -> Vec<T> {
        unreachable!("-Zassumptions-on-binders is not supported for r-a")
    }

    pub fn base_edges(&self) -> impl Iterator<Item = (T, T)> {
        unreachable!("-Zassumptions-on-binders is not supported for r-a");

        #[allow(unreachable_code)]
        [].into_iter()
    }
}
#[derive(Clone, Debug)]
#[cfg(not(feature = "nightly"))]
pub struct TransitiveRelationBuilder<T>(T);
#[cfg(not(feature = "nightly"))]
impl<T> TransitiveRelationBuilder<T> {
    pub fn freeze(self) -> TransitiveRelation<T> {
        unreachable!("-Zassumptions-on-binders is not supported for r-a")
    }

    pub fn add(&mut self, _: T, _: T) {
        unreachable!("-Zassumptions-on-binders is not supported for r-a")
    }
}
#[cfg(not(feature = "nightly"))]
impl<T> Default for TransitiveRelationBuilder<T> {
    fn default() -> Self {
        unreachable!("-Zassumptions-on-binders is not supported for r-a")
    }
}

use smallvec::SmallVec;

use crate::data_structures::IndexMap;
use crate::fold::TypeSuperFoldable;
use crate::inherent::*;
use crate::outlives::{Component, push_outlives_components};
use crate::predicates::Clause;
use crate::relate::{Relate, RelateResult, TypeRelation, VarianceDiagInfo};
use crate::visit::{TypeVisitable, TypeVisitableExt, TypeVisitor};
use crate::{
    AliasTy, Binder, BoundRegion, BoundRegionKind, BoundVar, BoundVariableKind, ClauseKind,
    DebruijnIndex, InferCtxtLike, Interner, IsRigid, OutlivesClause, Region, RegionKind, TyKind,
    TypeFoldable, TypeFolder, TypingMode, UniverseIndex, Variance, elaborate, max_universe,
    set_aliases_to_non_rigid,
};

#[derive_where(Clone; I: Interner)]
pub struct Assumptions<I: Interner> {
    pub type_outlives: Vec<Binder<I, OutlivesClause<I, I::Ty>>>,
    /// Known `'a: 'b` assumptions, stored as an edge from the outliving region to the
    /// outlived one, i.e. an edge `('a, 'b)` means `'a: 'b`. Constructors expect a relation
    /// with this direction, see [`regions_outlived_by`] and [`regions_outliving`] for how it
    /// is consumed.
    pub region_outlives: TransitiveRelation<Region<I>>,
    pub inverse_region_outlives: TransitiveRelation<Region<I>>,
}

impl<I: Interner> std::fmt::Debug for Assumptions<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        f.debug_struct("Assumptions")
            .field("type_outlives", &self.type_outlives)
            .field("region_graph", &"elided")
            .finish()
    }
}

impl<I: Interner> Assumptions<I> {
    pub fn empty() -> Self {
        Self {
            type_outlives: Vec::new(),
            region_outlives: TransitiveRelationBuilder::default().freeze(),
            inverse_region_outlives: TransitiveRelationBuilder::default().freeze(),
        }
    }

    /// Builds assumptions from `clauses`, elaborating them and keeping the outlives ones.
    ///
    /// Callers hand us their clauses straight from the environment, so we have to elaborate
    /// here to get at the implied outlives bounds:
    /// - a `Ty: 'a` clause tells us that every region component of `Ty` outlives `'a`, e.g.
    ///   `&'b u8: 'a` implies `'b: 'a`. Without it we'd fail to prove `'b: 'a` when leaving
    ///   the binder these assumptions belong to.
    /// - it also gives us the components as type outlives, e.g. `Vec<T>: 'a` implies `T: 'a`,
    ///   which we need for placeholder and alias outlives.
    /// - trait clauses imply their supertraits, so `T: Bound<'a>` where `trait Bound<'c>: 'c`
    ///   gives us `T: 'a`. This is why we take clauses rather than just the outlives ones:
    ///   filtering down to outlives before elaborating would throw those away.
    ///
    /// Only the clauses whose max universe is exactly `universe` are kept, which is what the
    /// solver wants when computing the assumptions of a single binder. This happens after
    /// elaboration on purpose, so a clause whose regions live in more than one universe still
    /// contributes its implied bounds to each of them: `(&'b u8, &'c u8): 'a` gives us
    /// `'c: 'a` in `'c`s universe even though the clause itself is in `'b`s.
    ///
    /// Use [`Assumptions::new_unelaborated`] when the caller needs the assumptions to be
    /// exactly the clauses it passed in.
    pub fn new(
        infcx: &impl InferCtxtLike<Interner = I>,
        clauses: impl IntoIterator<Item = Clause<I>>,
        region_outlives: TransitiveRelation<Region<I>>,
        universe: UniverseIndex,
    ) -> Self {
        let mut type_outlives = vec![];
        let mut region_outlives_builder = TransitiveRelationBuilder::default();
        for (r1, r2) in region_outlives.base_edges() {
            region_outlives_builder.add(r1, r2);
        }

        let clauses = elaborate::elaborate(infcx.cx(), clauses)
            .filter(|clause| max_universe(infcx, *clause) == universe);
        for clause in clauses {
            match clause.kind().skip_binder() {
                // The type outlives assumptions are kept around as they are required for
                // proving placeholder and alias outlives.
                ClauseKind::TypeOutlives(_) => {
                    type_outlives.push(clause.as_type_outlives_clause().unwrap());
                }
                ClauseKind::RegionOutlives(OutlivesClause(r1, r2)) => {
                    // `elaborate` drops the components which are bound inside of the type and
                    // bails on `for<'a> Ty: 'a`, so both regions here are free even though the
                    // clause itself may still be under a binder.
                    debug_assert!(!r1.is_bound() && !r2.is_bound());
                    region_outlives_builder.add(r1, r2);
                }
                // Anything else can't be used as an outlives assumption.
                _ => (),
            }
        }

        Self::new_unelaborated(type_outlives, region_outlives_builder.freeze())
    }

    /// Builds assumptions from exactly the given clauses, see [`Assumptions::new`] for when
    /// the clauses should get elaborated instead.
    pub fn new_unelaborated(
        type_outlives: Vec<Binder<I, OutlivesClause<I, I::Ty>>>,
        region_outlives: TransitiveRelation<Region<I>>,
    ) -> Self {
        Self {
            inverse_region_outlives: {
                let mut builder = TransitiveRelationBuilder::default();
                for (r1, r2) in region_outlives.base_edges() {
                    builder.add(r2, r1);
                }
                builder.freeze()
            },
            type_outlives,
            region_outlives,
        }
    }
}

/// The span stored in a [`RegionConstraint`] and friends.
///
/// Constraints are created with spans during type checking, but are also stored
/// without any span, e.g. in query responses, in which case [`NoSpan`] is used.
/// This trait exists so that code which is generic over the span only needs a
/// single bound instead of repeating all of the supertrait bounds.
pub trait ConstraintSpan: Clone + std::fmt::Debug + Eq + std::hash::Hash {}

/// Placeholder for constraints which do not carry a span, see [`ConstraintSpan`].
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
pub struct NoSpan;

impl ConstraintSpan for NoSpan {}

#[cfg(feature = "nightly")]
impl ConstraintSpan for rustc_span::Span {}

#[derive_where(Clone, Hash, PartialEq, Eq; I: Interner)]
#[derive(TypeVisitable_Generic, GenericTypeVisitable, TypeFoldable_Generic)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
pub enum LeafRegionConstraint<I: Interner> {
    Ambiguity,
    RegionOutlives(Region<I>, Region<I>),
    /// An alias-outlives constraint deferred to root region checking in minimal coroutine mode.
    /// It is never discharged or rewritten while eagerly handling placeholders.
    AliasOutlives(AliasTy<I>, Region<I>),
    /// Requirement that a (potentially higher ranked) alias outlives some (potentially higher ranked)
    /// region due to an assumption in the environment. This cannot be satisfied via component outlives
    /// or item bounds.
    ///
    /// We cannot eagerly look at assumptions as we are usually working with an incomplete set of assumptions
    /// and there may wind up being assumptions we can use to prove this when we're in a smaller universe.
    ///
    /// We eagerly destructure alias outlives requirements into region outlives requirements corresponding to
    /// component outlives & item bound outlives rules, leaving only param env candidates.
    AliasTyOutlivesViaEnv(Binder<I, (AliasTy<I>, Region<I>)>),
    /// This is an `I::Ty` for two reasons:
    /// 1. We need the type visitable impl to be able to `visit_ty` on this so canonicalization
    ///    knows about the placeholder
    /// 2. When exiting the trait solver there may be placeholder outlives corresponding to params
    ///    from the root universe. These need to be changed from a `Placeholder` to the original
    ///    `Param`.
    ///
    /// We cannot eagerly look at assumptions as we are usually working with an incomplete set of assumptions
    /// and there may wind up being assumptions we can use to prove this when we're in a smaller universe.
    PlaceholderTyOutlives(I::Ty, Region<I>),
}

impl<I: Interner> std::fmt::Debug for LeafRegionConstraint<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        match self {
            Self::Ambiguity => f.write_str("ambiguity"),
            Self::RegionOutlives(r1, r2) => {
                r1.fmt(f)?;
                f.write_str(": ")?;
                r2.fmt(f)
            }
            Self::AliasOutlives(alias, r) => {
                alias.fmt(f)?;
                f.write_str(": ")?;
                r.fmt(f)
            }
            Self::AliasTyOutlivesViaEnv(bound_outlives) => {
                f.write_str("for<")?;
                bound_outlives.bound_vars().fmt(f)?;
                f.write_str(">")?;
                let (ty, r) = bound_outlives.skip_binder();
                ty.fmt(f)?;
                f.write_str(": ")?;
                r.fmt(f)
            }
            Self::PlaceholderTyOutlives(ty, r) => {
                ty.fmt(f)?;
                f.write_str(": ")?;
                r.fmt(f)
            }
        }
    }
}

#[derive_where(Clone, Hash, PartialEq, Eq; I: Interner, S)]
#[derive(TypeVisitable_Generic, GenericTypeVisitable, TypeFoldable_Generic)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
/// An OR of AND of LEAF constraints. Always in "canonical form" meaning:
/// - No AND is a superset of another AND
/// - All ANDs are in canonical form
/// - If any AND is empty, i.e. trivially true, it is the only AND
// FIXME(-Zassumptions-on-binders): move to a separate module to avoid accidental
// mutation in this module?
pub struct Or<I: Interner, S: Clone + std::fmt::Debug = NoSpan>(SmallVec<[And<I, S>; 1]>);
impl<I: Interner> Or<I> {
    pub fn with_spans<S: ConstraintSpan>(self, span: S) -> Or<I, S> {
        Or(self.0.into_iter().map(|and| and.with_spans(span.clone())).collect())
    }
}
enum AndRelation {
    /// example:
    /// existed: OR(AND('a: 'b))
    /// new: AND('a: 'b, 'b: 'c)
    Subset,

    /// example:
    /// existed: OR(AND('a: 'b, 'b: 'c))
    /// new: AND('a: 'b)
    Superset,

    /// example:
    /// existed: OR(AND('a: 'b))
    /// new: AND('a: 'c)
    Incomparable,
}

impl<I: Interner, S: ConstraintSpan> Or<I, S> {
    pub fn new_true() -> Self {
        Self(SmallVec::from_buf([And::new_true()]))
    }

    pub fn is_true(&self) -> bool {
        // OR([AND([])])
        if let [and] = &*self.0
            && and.0.is_empty()
        {
            true
        } else {
            false
        }
    }

    pub fn new_false() -> Self {
        Self(SmallVec::new())
    }

    pub fn is_false(&self) -> bool {
        // OR([])
        self.0.is_empty()
    }

    pub fn new(i: impl IntoIterator<Item = And<I, S>>) -> Self {
        let mut new_ands: SmallVec<[And<I, S>; _]> = SmallVec::new();

        for and in i {
            // An empty AND is trivially true, which makes the whole OR true no matter what the
            // other candidates are. `And::new` discards leaf constraints which are trivially
            // true, so this is how e.g. a reflexive `'a: 'a` candidate discharges an OR.
            if and.0.is_empty() {
                return Self::new_true();
            }

            // Currently, this is a more general canonical form:
            // comparing the existing `new_ands` with a new `and`,
            // we always keep the and with fewer constraints in new_ands.
            // In particular, the equivalent case is also classified under the subset branch, and no push operation is performed.
            let mut is_subset_new = false;
            new_ands.retain(|c| {
                let relation = c.compare_and_relation(&and);
                match relation {
                    AndRelation::Superset => false,
                    AndRelation::Subset => {
                        is_subset_new = true;
                        return true;
                    }
                    AndRelation::Incomparable => true,
                }
            });
            if is_subset_new {
                continue;
            }
            new_ands.push(and);
        }

        Self(new_ands)
    }

    pub fn new_ambig(s: S) -> Self {
        Or::new_leaf(LeafRegionConstraint::Ambiguity, s)
    }

    pub fn new_leaf(l: LeafRegionConstraint<I>, s: S) -> Self {
        Or::new([And::new([(l, s)])])
    }

    pub fn build_and(a: Or<I, S>, b: Or<I, S>) -> Self {
        // FIXME(-Zassumptions-on-binders): probably bad for perf, doing a lot of reallocating
        // and whatnot here :3

        // Important: keeps `ands` empty if either `b_and` or `a_and` is empty
        let mut ands = Vec::new();
        for b_and in b.0 {
            for a_and in a.0.clone().into_iter() {
                ands.push(And::new(a_and.0.into_iter().chain(b_and.0.clone())))
            }
        }

        Or::new(ands)
    }

    pub fn build_or(a: Or<I, S>, b: Or<I, S>) -> Self {
        Or::new(a.0.into_iter().chain(b.0))
    }

    pub fn without_spans(self) -> Or<I> {
        Or(self.0.into_iter().map(|and| and.without_spans()).collect())
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> std::fmt::Debug for Or<I, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_empty() {
            f.write_str("false")
        } else if let [single] = &*self.0 {
            single.fmt(f)
        } else {
            f.write_str("or ")?;
            f.debug_set().entries(&self.0).finish()
        }
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> IntoIterator for Or<I, S> {
    type Item = And<I, S>;
    type IntoIter = <SmallVec<[And<I, S>; 1]> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, I: Interner, S: Clone + std::fmt::Debug> IntoIterator for &'a Or<I, S> {
    type Item = &'a And<I, S>;
    type IntoIter = <&'a SmallVec<[And<I, S>; 1]> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        (&self.0).into_iter()
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> Deref for Or<I, S> {
    type Target = SmallVec<[And<I, S>; 1]>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive_where(Clone, Hash, PartialEq, Eq; I: Interner, S)]
#[derive(TypeVisitable_Generic, GenericTypeVisitable, TypeFoldable_Generic)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
/// An AND of leaf constraints. Always in "canonical form", meaning:
/// - No leaf constraints are present twice in this AND
/// - No leaf constraint is trivially true, i.e. a reflexive `'a: 'a` or a `'static: 'whatever`.
/// - Bound vars are always Anon
// FIXME(-Zassumptions-on-binders): move to a separate module to avoid accidental
// mutation in this module?
pub struct And<I: Interner, S: Clone + std::fmt::Debug = NoSpan>(
    SmallVec<[(LeafRegionConstraint<I>, S); 1]>,
);
impl<I: Interner> And<I> {
    pub fn with_spans<S: ConstraintSpan>(self, span: S) -> And<I, S> {
        And(self.0.into_iter().map(|(leaf, _)| (leaf, span.clone())).collect())
    }
}
impl<I: Interner, S: ConstraintSpan> And<I, S> {
    pub fn new_true() -> Self {
        Self(SmallVec::new())
    }

    pub fn new(i: impl IntoIterator<Item = (LeafRegionConstraint<I>, S)>) -> Self {
        let mut seen = IndexSet::new();
        And(i
            .into_iter()
            .filter(|(leaf, _)| {
                leaf.debug_assert_anon_bound_vars();
                // Outlives is reflexive so a `'a: 'a` leaf is always true and carries no
                // information. Dropping it here keeps the rest of the code from having to special
                // case it, and is what lets an OR with a reflexive candidate be recognized as true.
                if let LeafRegionConstraint::RegionOutlives(r1, r2) = leaf
                    && (r1 == r2 || r1.is_static())
                {
                    return false;
                }

                if seen.contains(leaf) {
                    false
                } else {
                    seen.insert(leaf.clone());
                    true
                }
            })
            .collect())
    }

    /// Return the index of the added leaf.
    /// It's not necessarily the last entry since we have deduplication.
    pub fn add(&mut self, leaf: LeafRegionConstraint<I>, span: S) -> Option<usize> {
        if let LeafRegionConstraint::RegionOutlives(r1, r2) = leaf
            && r1 == r2
        {
            return None;
        }
        self.0.iter().position(|(x, _)| x == &leaf).or_else(|| {
            self.0.push((leaf, span));
            Some(self.0.len() - 1)
        })
    }

    pub fn pop(&mut self) -> Option<(LeafRegionConstraint<I>, S)> {
        self.0.pop()
    }

    fn compare_and_relation(&self, other: &And<I, S>) -> AndRelation {
        let this = self.clone().0;
        let other = other.clone().0;

        // if newcome is superset
        // In particular, the equivalent case is also classified under the subset branch
        if this.iter().all(|(c1, _)| other.iter().any(|(c2, _)| c1 == c2)) {
            return AndRelation::Subset;
        }

        // if newcome is subset
        if other.iter().all(|(c2, _)| this.iter().any(|(c1, _)| c1 == c2)) {
            return AndRelation::Superset;
        }
        return AndRelation::Incomparable;
    }

    pub fn without_spans(self) -> And<I> {
        And(self.0.into_iter().map(|(leaf, _)| (leaf, NoSpan)).collect())
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> std::fmt::Debug for And<I, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_empty() {
            f.write_str("true")
        } else if let [(single, _span)] = &*self.0 {
            single.fmt(f)
        } else {
            f.write_str("and ")?;
            f.debug_set().entries(self.iter().map(|(l, _)| l)).finish()
        }
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> IntoIterator for And<I, S> {
    type Item = (LeafRegionConstraint<I>, S);
    type IntoIter = <SmallVec<[(LeafRegionConstraint<I>, S); 1]> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, I: Interner, S: Clone + std::fmt::Debug> IntoIterator for &'a And<I, S> {
    type Item = &'a (LeafRegionConstraint<I>, S);
    type IntoIter = <&'a SmallVec<[(LeafRegionConstraint<I>, S); 1]> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        (&self.0).into_iter()
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> Deref for And<I, S> {
    type Target = SmallVec<[(LeafRegionConstraint<I>, S); 1]>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive_where(Clone, Hash, PartialEq, Eq; I: Interner, S)]
#[derive(TypeVisitable_Generic, GenericTypeVisitable, TypeFoldable_Generic)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
/// An `And` and an `Or` constraint both in canonical forms, with two additional constraints:
/// - If the `or_constraint` is false then the `and_constraint` is empty
/// - The `or_constraint` does not have any constraints present in all of its inner `And`s
///    - i.e. `OR ( AND ('a: 'b, 'b: 'c), AND ('a: 'b, 'b: 'd))` is not a thing
/// - The OR constraint is in canonical form
/// - The AND constraint is in canonical form
///
/// This should be thought of as an AND consisting of a set of LEAF constraints as well
/// as a single OR constraint.
pub struct RegionConstraint<I: Interner, S: Clone + std::fmt::Debug = NoSpan> {
    pub and_constraint: And<I, S>,
    pub or_constraint: Or<I, S>,
}

impl<I: Interner> RegionConstraint<I> {
    pub fn with_spans<S: ConstraintSpan>(self, span: S) -> RegionConstraint<I, S> {
        RegionConstraint {
            and_constraint: self.and_constraint.with_spans(span.clone()),
            or_constraint: self.or_constraint.with_spans(span.clone()),
        }
    }
}
impl<I: Interner, S: ConstraintSpan> RegionConstraint<I, S> {
    pub fn new_from_or(or: Or<I, S>) -> Self {
        let Some(fst) = or.0.get(0).clone() else {
            return RegionConstraint::new_false();
        };
        let mut and_constraint = fst.0.to_vec();

        for and in or.0.split_first().unwrap().1 {
            and_constraint.retain(|(c, _)| and.0.iter().any(|(c2, _)| c == c2));
        }
        let and_constraint = And::new(and_constraint);

        let or_constraint = Or::new(or.0.into_iter().map(|and| {
            And::new(
                and.0.into_iter().filter(|(c, _)| and_constraint.0.iter().all(|(s_c, _)| c != s_c)),
            )
        }));

        Self {
            and_constraint: if or_constraint.is_false() { And::new_true() } else { and_constraint },
            or_constraint,
        }
    }

    pub fn splatted_and_constraints(&self) -> Or<I, S> {
        Or::new(self.or_constraint.0.iter().map(|and| {
            And::new(and.0.iter().cloned().chain(self.and_constraint.0.iter().cloned()))
        }))
    }

    pub fn build_and(a: RegionConstraint<I, S>, b: RegionConstraint<I, S>) -> Self {
        let and_constraint = And::new(a.and_constraint.0.into_iter().chain(b.and_constraint.0));
        let or_constraint = Or::build_and(a.or_constraint, b.or_constraint);

        Self {
            and_constraint: if or_constraint.is_false() { And::new_true() } else { and_constraint },
            or_constraint,
        }
    }

    pub fn build_or(a: RegionConstraint<I, S>, b: RegionConstraint<I, S>) -> Self {
        Self::new_from_or(Or::build_or(a.splatted_and_constraints(), b.splatted_and_constraints()))
    }

    pub fn new_true() -> Self {
        Self { and_constraint: And::new_true(), or_constraint: Or::new_true() }
    }

    pub fn is_true(&self) -> bool {
        self.and_constraint.0.is_empty() && self.or_constraint.is_true()
    }

    pub fn new_false() -> Self {
        Self { and_constraint: And::new_true(), or_constraint: Or::new_false() }
    }

    pub fn is_false(&self) -> bool {
        self.or_constraint.is_false()
    }

    pub fn new_ambig(span: S) -> Self {
        Self {
            and_constraint: And::new([(LeafRegionConstraint::Ambiguity, span)]),
            or_constraint: Or::new_true(),
        }
    }

    pub fn is_ambig(&self) -> bool {
        if let [(c, _)] = &*self.and_constraint.0
            && c.is_ambig()
            && self.or_constraint.is_true()
        {
            true
        } else {
            false
        }
    }

    pub fn without_spans(self) -> RegionConstraint<I> {
        RegionConstraint {
            and_constraint: self.and_constraint.without_spans(),
            or_constraint: self.or_constraint.without_spans(),
        }
    }

    pub fn new_leaf(l: LeafRegionConstraint<I>, s: S) -> Self {
        RegionConstraint { and_constraint: And::new([(l, s)]), or_constraint: Or::new_true() }
    }
}

impl<I: Interner, S: Clone + std::fmt::Debug> std::fmt::Debug for RegionConstraint<I, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let [single_or] = &*self.or_constraint.0
            && single_or.0.is_empty()
        {
            self.and_constraint.fmt(f)
        } else if self.and_constraint.0.is_empty() {
            self.or_constraint.fmt(f)
        } else {
            f.write_str("and ")?;
            f.debug_set().entries(&self.and_constraint.0).entry(&self.or_constraint).finish()
        }
    }
}

impl<I: Interner> LeafRegionConstraint<I> {
    pub fn is_ambig(&self) -> bool {
        matches!(self, Self::Ambiguity)
    }
    fn debug_assert_anon_bound_vars(&self) {
        if let AliasTyOutlivesViaEnv(binder) = self {
            for kind in binder.bound_vars().iter() {
                match kind {
                    BoundVariableKind::Ty(BoundTyKind::Anon)
                    | BoundVariableKind::Region(BoundRegionKind::Anon)
                    | BoundVariableKind::Const => {}
                    BoundVariableKind::Ty(BoundTyKind::Param(_))
                    | BoundVariableKind::Region(
                        BoundRegionKind::Named(_)
                        | BoundRegionKind::NamedForPrinting(_)
                        | BoundRegionKind::ClosureEnv,
                    ) => debug_assert!(false),
                }
            }
        }
    }
}

/// Takes any constraints involving placeholders from the current universe and eagerly checks them.
/// Full assumptions-on-binders mode can do this a few ways:
/// - There's an assumption on the binder introducing the placeholder which means the constraint is satisfied (true)
/// - There's assumptions on the binder introducing the placeholder which allow us to rewrite the constraint in
///    terms of lower universe variables. For example given `for<'a> where('b: 'a) { prove(T: '!a_u1) }` we can
///    convert this constraint to `T: 'b` which no longer references anything from `u1`.
/// - There are no relevant assumptions so we can neither rewrite the constraint nor consider it satisfied (false)
/// - We failed to compute the full set of assumptions when entering the binder corresponding to `u`. (ambiguity)
///
/// After handling all of the region constraints in `u` we then evaluate the entire constraint as much as possible,
/// propagating true/false/ambiguity as close to the root of the constraint as we can. The returned constraint should
/// be checked for whether it is true/false/ambiguous as that should affect the result of whatever operation required
/// entering the binder corresponding to `u`.
///
/// Minimal coroutine mode reuses the same pipeline, except it only discharges constraints directly
/// implied by `u`'s assumptions (without rewriting them into lower universes) and leaves any
/// unsatisfied constraints intact so they propagate to the root inference context.
#[instrument(level = "debug", skip(infcx), ret)]
pub fn eagerly_handle_placeholders_in_universe<Infcx: InferCtxtLike<Interner = I>, I: Interner>(
    infcx: &Infcx,
    constraint: RegionConstraint<I>,
    u: UniverseIndex,
) -> RegionConstraint<I> {
    assert!(u > UniverseIndex::ROOT, "eagerly handle placeholders called for root universe");

    let constraint = infcx.deeply_resolve_via_unification_table(constraint);
    let assumptions = infcx.get_placeholder_assumptions(u);

    // 1. rewrite type outlives constraints involving things from `u` into either region constraints
    //     involving things from `u` or type outlives constraints not involving things from `u`
    //
    //    IOW, in full mode we only want to encounter things from `u` as part of region outlives
    //    constraints. In minimal coroutine mode, we only discharge placeholder type-outlives
    //    constraints directly implied by `assumptions` and leave all other type-outlives
    //    constraints intact for root checking.
    let constraint = rewrite_type_outlives_constraints_in_universe_for_eager_placeholder_handling(
        infcx,
        constraint,
        u,
        &assumptions,
    );

    // 2. compute transitive region outlives and get a new set of region outlives constraints by
    //     looking for every region which either a placeholder_u flows into it, or it flows into
    //     the placeholder.
    let constraint = compute_new_region_constraints(infcx, constraint, u);

    // 3. rewrite region outlives constraints (potentially to false/true)
    let constraint =
        pull_region_outlives_constraints_out_of_universe(infcx, constraint, u, &assumptions);

    constraint
}

/// Filter our region constraints to not include constraints between region variables from `u` and
/// other regions as those are always satisfied. This requires some care to handle correctly for example:
/// `'!a_u1: '?x_u1: '!b_u1` should result in us requiring `'!a_u1: '!b_u1` rather than dropping the two
/// constraints entirely.
///
/// In full mode, the only constraints involving things from `u` should be region outlives constraints
/// at this point. Type outlives constraints should have been handled already either by destructuring
/// into region outlives or by being rewritten in terms of smaller universe variables.
/// In minimal coroutine mode, unsatisfied type-outlives and deferred `AliasOutlives` constraints may
/// still mention `u` (or an inner universe); any region variables referenced by those retained
/// constraints are preserved so their region bounds are not dropped.
#[instrument(level = "debug", skip(infcx), ret)]
fn compute_new_region_constraints<Infcx: InferCtxtLike<Interner = I>, I: Interner>(
    infcx: &Infcx,
    constraint: RegionConstraint<I>,
    u: UniverseIndex,
) -> RegionConstraint<I> {
    use LeafRegionConstraint::*;

    struct CollectRegionVars<I: Interner>(IndexSet<Region<I>>);
    impl<I: Interner> TypeVisitor<I> for CollectRegionVars<I> {
        type Result = ();

        fn visit_region(&mut self, r: Region<I>) {
            if matches!(r.kind(), RegionKind::ReVar(..)) {
                self.0.insert(r);
            }
        }
    }

    let extend_from_and = |edges: &mut Vec<(Region<I>, Region<I>)>,
                           constraints: &mut Vec<(LeafRegionConstraint<I>, NoSpan)>,
                           and: &And<I>| {
        for (c, NoSpan) in &and.0 {
            match c {
                Ambiguity
                | AliasOutlives(..)
                | PlaceholderTyOutlives(..)
                | AliasTyOutlivesViaEnv(..) => constraints.push((c.clone(), NoSpan)),
                RegionOutlives(r1, r2) => edges.push((*r1, *r2)),
            }
        }
    };

    let mut base_edges = Vec::new();
    let mut base_constraints = Vec::new();
    extend_from_and(&mut base_edges, &mut base_constraints, &constraint.and_constraint);

    let mut new_ands = Vec::new();
    for and in &constraint.or_constraint.0 {
        let mut edges = base_edges.clone();
        let mut constraints = base_constraints.clone();
        extend_from_and(&mut edges, &mut constraints, and);

        // Any region variable still referenced by a retained non-`RegionOutlives` leaf
        // (possible in minimal coroutine mode) cannot be eliminated without dropping its bounds.
        let mut leaked_region_vars = CollectRegionVars(IndexSet::new());
        if infcx.cx().assumptions_on_binders_min_coroutines() {
            for (c, NoSpan) in &constraints {
                use LeafRegionConstraint::*;
                match c {
                    AliasOutlives(..) | AliasTyOutlivesViaEnv(..) | PlaceholderTyOutlives(..) => {
                        c.visit_with(&mut leaked_region_vars)
                    }
                    RegionOutlives(..) | Ambiguity => (),
                }
            }
        }

        // We want to retain any region constraints between two "placeholder-likes", where a
        // placeholder-like is a placeholder/param/'static, a variable in a lower universe, or a
        // variable still referenced by a retained non-`RegionOutlives` constraint.
        let is_placeholder_like = |r: Region<I>| match r.kind() {
            RegionKind::ReLateParam(..)
            | RegionKind::ReEarlyParam(..)
            | RegionKind::RePlaceholder(..)
            | RegionKind::ReStatic => true,
            RegionKind::ReVar(..) => {
                max_universe(infcx, r) < u || leaked_region_vars.0.contains(&r)
            }
            RegionKind::ReError(..) => false,
            RegionKind::ReErased | RegionKind::ReBound(..) => unreachable!(),
        };

        // Eliminate only non-placeholder-like region variables by replacing paths
        // `p_ub: ?v_1: ...: ?v_k: p_lb` with `p_ub: p_lb`, without adding transitive edges
        // across placeholder-like regions (which would invent new constraints involving `u`
        // that cannot be discharged after dropping a satisfied assumption edge). E.g.
        // ```
        // core::test_binder_constraints! {
        //    impl<'a: 'b, 'b> {
        //         forall<'w> where 'b: 'w {
        //             'b: 'w,
        //             'a: 'b,
        //         } expect {
        //             'a: 'b,
        //             'a: 'w
        //         }
        //     }
        // }
        //```
        // Here `'a: 'b` is perfectly satisfiable, but `'a: 'w` is unable to be known
        // to be satisfied without full assumptions on binders
        let mut var_flows_builder = TransitiveRelationBuilder::default();
        let mut placeholder_flows_var: IndexMap<Region<I>, Vec<Region<I>>> = IndexMap::default();
        let mut var_flows_placeholder: IndexMap<Region<I>, Vec<Region<I>>> = IndexMap::default();

        for (ub, lb) in edges {
            if matches!(ub.kind(), RegionKind::ReError(..))
                || matches!(lb.kind(), RegionKind::ReError(..))
            {
                continue;
            }
            match (is_placeholder_like(ub), is_placeholder_like(lb)) {
                (true, true) => constraints.push((RegionOutlives(ub, lb), NoSpan)),
                (false, false) => var_flows_builder.add(lb, ub),
                (false, true) => placeholder_flows_var.entry(lb).or_default().push(ub),
                (true, false) => var_flows_placeholder.entry(lb).or_default().push(ub),
            }
        }

        // Fast path: if there are no edges from placeholders to vars, or no edges from vars
        // to placeholders, there can't be any path between placeholders going through a var.
        if !placeholder_flows_var.is_empty() && !var_flows_placeholder.is_empty() {
            let var_flow = var_flows_builder.freeze();
            for (lb, first_vars) in placeholder_flows_var {
                for first_var in first_vars {
                    for last_var in
                        var_flow.reachable_from(first_var).into_iter().chain([first_var])
                    {
                        if let Some(ubs) = var_flows_placeholder.get(&last_var) {
                            for &ub in ubs {
                                constraints.push((RegionOutlives(ub, lb), NoSpan));
                            }
                        }
                    }
                }
            }
        }

        new_ands.push(Or::new([And::new(constraints)]))
    }

    // FIXME(-Zassumptions-on-binders): probably bad for perf!
    RegionConstraint::new_from_or(
        new_ands.into_iter().fold(Or::new_false(), |acc, c| Or::build_or(acc, c)),
    )
}

/// Handles converting region outlives constraints involving placeholders from `u` into OR constraints
/// involving regions from smaller universes with known relationships to the placeholder. For example:
/// ```ignore (not rust)
/// for<'a, 'b> where(
///     'c: 'b, 'd: 'b,
///     'a: 'e, 'a: 'f,
/// ) {
///     'a_u1: 'b_u1
/// }
/// ```
/// will get converted to:
/// ```ignore (not rust)
/// OR(
///     'e: 'c,
///     'e: 'd,
///     'f: 'c,
///     'f: 'd,
/// )
/// ```
/// if we are handling constraints in `u1`.
#[instrument(level = "debug", skip(infcx), ret)]
fn pull_region_outlives_constraints_out_of_universe<
    Infcx: InferCtxtLike<Interner = I>,
    I: Interner,
>(
    infcx: &Infcx,
    constraint: RegionConstraint<I>,
    u: UniverseIndex,
    assumptions: &Assumptions<I>,
) -> RegionConstraint<I> {
    // FIXME(-Zassumptions-on-binders): we don't lower universes of region variables when exiting `u`
    // this seems dubious/potentially wrong? we can't just blindly do this though as if we had something
    // like `!T_u -> ?x_u -> !U_u` then lowering `?x` to `u-1` when exiting `u` would be wrong.
    //
    // I'm not even sure this would be necessary given we filter out region constraints involving regions#
    // from the current universe and only retain those between placeholders.

    use LeafRegionConstraint::*;

    let pull_and = |and: And<I>| {
        let mut pulled_constraints = Vec::new();
        for (c, span) in and.0 {
            match c {
                AliasOutlives(..) => pulled_constraints.push(Or::new_leaf(c, span)),
                Ambiguity | PlaceholderTyOutlives(..) | AliasTyOutlivesViaEnv(..) => {
                    if !infcx.cx().assumptions_on_binders_min_coroutines() {
                        assert!(max_universe(infcx, c.clone()) < u);
                    }
                    pulled_constraints.push(Or::new_leaf(c, span));
                }
                RegionOutlives(region_1, region_2) => {
                    if !infcx.cx().assumptions_on_binders_min_coroutines() {
                        assert!(max_universe(infcx, c.clone()) <= u);
                    }
                    let region_1_u = max_universe(infcx, region_1);
                    let region_2_u = max_universe(infcx, region_2);

                    if region_1_u.max(region_2_u) != u {
                        pulled_constraints.push(Or::new_leaf(c, span));
                        continue;
                    }

                    // The constraint may already be entailed by the assumptions of the binder we are
                    // leaving, e.g. `for<'a, 'b> where 'b: 'a { 'b: 'a }`. There is nothing to lift into
                    // a smaller universe in that case, and looking for lower universe candidates would
                    // wrongly result in `Or([])` whenever the placeholders have no lower universe bounds.
                    if regions_outlived_by(region_1, assumptions).any(|r| r == region_2) {
                        continue;
                    }

                    // Minimal coroutine mode does not rewrite region constraints into lower
                    // universes or reject unsatisfied constraints eagerly; propagate them to the
                    // root instead.
                    if infcx.cx().assumptions_on_binders_min_coroutines() {
                        pulled_constraints.push(Or::new_leaf(c, span));
                        continue;
                    }

                    let mut candidates = vec![];

                    for ub in regions_outlived_by(region_1, assumptions)
                        .filter(|r| max_universe(infcx, *r) < u)
                    {
                        // FIXME(-Zassumptions-on-binders): if `region_2` is in a smaller universe there'll be both
                        // `'region_2` and `'static` as lower bounds which seems... unfortunate and may cause us to
                        // add a bunch of duplicate `'ub: 'static` candidates the more binders we leave.
                        for lb in regions_outliving(region_2, assumptions, infcx.cx())
                            .filter(|r| max_universe(infcx, *r) < u)
                        {
                            // As long as any region outlived by `region_1` outlives any region region which
                            // `region_2` outlives, we know that `region_1: region_2` holds. In other words,
                            // there exists some set of 4 regions for which `'r1: 'i1` `'i1: 'i2` `'i2: 'r2`
                            candidates.push((RegionOutlives(ub, lb), NoSpan));
                        }
                    }

                    pulled_constraints.push(Or::new(candidates.into_iter().map(|c| And::new([c]))));
                }
            };
        }

        pulled_constraints.into_iter().fold(Or::new_true(), |acc, c| Or::build_and(acc, c))
    };

    let and_constraint = pull_and(constraint.and_constraint);
    let or_constraint = constraint
        .or_constraint
        .0
        .into_iter()
        .fold(Or::new_false(), |acc, c| Or::build_or(acc, pull_and(c)));
    RegionConstraint::new_from_or(Or::build_and(and_constraint, or_constraint))
}

#[derive_where(Debug; I: Interner, S)]
pub struct RootDestructuredConstraints<I: Interner, S: Clone + std::fmt::Debug> {
    pub constraint: RegionConstraint<I, S>,
    pub failing_leafs: Vec<(LeafRegionConstraint<I>, S)>,
}

/// Converts a type-outlives constraint into constraints for the components of the type.
#[instrument(level = "debug", skip(cx), ret)]
pub fn destructure_type_outlives<I: Interner, S: ConstraintSpan>(
    cx: I,
    ty: I::Ty,
    r: Region<I>,
    span: S,
) -> Or<I, S> {
    let mut components = Default::default();
    push_outlives_components(cx, ty, &mut components);
    destructure_type_outlives_components(cx, &components, r, span)
}

fn destructure_type_outlives_components<I: Interner, S: ConstraintSpan>(
    cx: I,
    components: &[Component<I>],
    r: Region<I>,
    span: S,
) -> Or<I, S> {
    components.into_iter().fold(Or::new_true(), |acc, component| {
        Or::build_and(acc, destructure_type_outlives_component(cx, component, r, span.clone()))
    })
}

fn destructure_type_outlives_component<I: Interner, S: ConstraintSpan>(
    cx: I,
    component: &Component<I>,
    r: Region<I>,
    span: S,
) -> Or<I, S> {
    use LeafRegionConstraint::*;

    match component {
        Component::Region(component_r) => Or::new_leaf(RegionOutlives(*component_r, r), span),
        Component::Param(param) => {
            Or::new_leaf(PlaceholderTyOutlives(Ty::new_param(cx, *param), r), span)
        }
        Component::Placeholder(placeholder) => {
            Or::new_leaf(PlaceholderTyOutlives(Ty::new_placeholder(cx, *placeholder), r), span)
        }
        Component::Alias(_, alias) if cx.assumptions_on_binders_min_coroutines() => {
            Or::new_leaf(AliasOutlives(*alias, r), span)
        }
        Component::Alias(_, alias) => {
            let item_bound_outlives = Or::new(
                crate::outlives::declared_bounds_from_definition(cx, *alias)
                    .map(|bound| And::new([(RegionOutlives(bound, r), span.clone())])),
            );
            let where_clause_outlives =
                Or::new_leaf(AliasTyOutlivesViaEnv(Binder::dummy((*alias, r))), span.clone());

            let mut components = Default::default();
            crate::outlives::compute_alias_components_recursive(cx, *alias, &mut components);
            let components_outlives =
                destructure_type_outlives_components(cx, &components, r, span);

            Or::build_or(
                Or::build_or(item_bound_outlives, where_clause_outlives),
                components_outlives,
            )
        }
        Component::UnresolvedInferenceVariable(_) => {
            panic!("Shouldn't destructure type outlives when ty vars exist")
        }
        Component::EscapingAlias(components) => {
            destructure_type_outlives_components(cx, components, r, span)
        }
    }
}

/// Converts placeholder and environment-only alias constraints at the end of type checking,
/// once the complete set of assumptions is known. `AliasOutlives` leaves (and
/// `PlaceholderTyOutlives` leaves under `min_coroutines`) are retained for lowering with the
/// stable `TypeOutlives` machinery.
#[instrument(level = "debug", skip(infcx), ret)]
pub fn destructure_type_outlives_constraints_in_root<
    Infcx: InferCtxtLike<Interner = I>,
    I: Interner,
    S: ConstraintSpan,
>(
    infcx: &Infcx,
    constraint: RegionConstraint<I, S>,
    assumptions: &Assumptions<I>,
) -> RootDestructuredConstraints<I, S> {
    use LeafRegionConstraint::*;

    let mut failing_leafs: Vec<(LeafRegionConstraint<I>, S)> = vec![];
    let mut destructure_and = |and: &And<I, S>| {
        debug!("rewriting and: {:?}", and);
        let mut destructured_constraints = Vec::new();
        for (c, span) in &and.0 {
            match c {
                Ambiguity | RegionOutlives(..) | AliasOutlives(..) => {
                    destructured_constraints.push(Or::new_leaf(c.clone(), span.clone()))
                }
                PlaceholderTyOutlives(..) if infcx.cx().assumptions_on_binders_min_coroutines() => {
                    destructured_constraints.push(Or::new_leaf(c.clone(), span.clone()))
                }
                PlaceholderTyOutlives(ty, r) => {
                    let contents =
                        Or::new(regions_outlived_by_placeholder(*ty, assumptions, infcx.cx()).map(
                            move |assumption_r| {
                                And::new([(RegionOutlives(assumption_r, *r), span.clone())])
                            },
                        ));
                    if contents.is_false() {
                        failing_leafs.push((c.clone(), span.clone()));
                    }
                    destructured_constraints.push(contents)
                }
                AliasTyOutlivesViaEnv(bound_outlives) => {
                    let content = alias_outlives_candidates_from_assumptions(
                        infcx,
                        *bound_outlives,
                        assumptions,
                    )
                    .with_spans(span.clone());
                    if content.is_false() {
                        failing_leafs.push((c.clone(), span.clone()));
                    }
                    destructured_constraints.push(content);
                }
            }
        }
        debug!(?destructured_constraints);
        let merged_constraints = destructured_constraints
            .into_iter()
            .fold(Or::new_true(), |acc, c| Or::build_and(acc, c));
        debug!(?merged_constraints);
        merged_constraints
    };

    let and_constraint = destructure_and(&constraint.and_constraint);
    let or_constraint = constraint
        .or_constraint
        .0
        .into_iter()
        .fold(Or::new_false(), |acc, c| Or::build_or(acc, destructure_and(&c)));

    RootDestructuredConstraints {
        constraint: RegionConstraint::new_from_or(Or::build_and(and_constraint, or_constraint)),
        failing_leafs,
    }
}

/// Converts type outlives constraints into either region outlives constraints, or type outlives
/// constraints which do not contain anything from `u`. Deferred `AliasOutlives` leaves are
/// passed through unchanged.
///
/// This only works off assumptions associated with the binder corresponding to `u` both for
/// perf reasons and because the full set of region assumptions is not known during type checking
/// due to closure signature inference.
///
/// This only really causes problems for higher-ranked outlives assumptions, for example if we have
/// `where for<'a> <T as Trait<'a>>::Assoc: 'b` then we can't use that to prove `<T as Trait<'!c>>::Assoc: 'b`
/// until we are in the root context. See comments inside this function for more detail.
#[instrument(level = "debug", skip(infcx), ret)]
fn rewrite_type_outlives_constraints_in_universe_for_eager_placeholder_handling<
    Infcx: InferCtxtLike<Interner = I>,
    I: Interner,
>(
    infcx: &Infcx,
    constraint: RegionConstraint<I>,
    u: UniverseIndex,
    assumptions: &Assumptions<I>,
) -> RegionConstraint<I> {
    use LeafRegionConstraint::*;

    let rewrite_and = |and: And<I>| {
        let mut rewritten_constraints = Vec::new();
        for (c, NoSpan) in and.0 {
            if !infcx.cx().assumptions_on_binders_min_coroutines() {
                assert!(
                    max_universe(infcx, c.clone()) <= u,
                    "constraint {:?} contains terms from a larger universe than {:?}",
                    c,
                    u
                );
            }
            match c {
                Ambiguity | RegionOutlives(..) | AliasOutlives(..) => {
                    rewritten_constraints.push(Or::new_leaf(c, NoSpan))
                }
                PlaceholderTyOutlives(ty, region) => {
                    rewritten_constraints.push(rewrite_placeholder_ty_outlives_constraints_in_universe_for_eager_placeholder_handling(infcx, ty, region, u, assumptions));
                }
                AliasTyOutlivesViaEnv(bound_outlives) => {
                    rewritten_constraints.push(rewrite_alias_ty_outlives_constraints_in_universe_for_eager_placeholder_handling(infcx, bound_outlives, u, assumptions));
                }
            }
        }
        rewritten_constraints.into_iter().fold(Or::new_true(), |acc, c| Or::build_and(acc, c))
    };

    let and_constraint = rewrite_and(constraint.and_constraint);
    let or_constraint = constraint
        .or_constraint
        .0
        .into_iter()
        .fold(Or::new_false(), |acc, c| Or::build_or(acc, rewrite_and(c)));

    RegionConstraint::new_from_or(Or::build_and(and_constraint, or_constraint))
}

#[instrument(level = "debug", skip(infcx), ret)]
fn rewrite_placeholder_ty_outlives_constraints_in_universe_for_eager_placeholder_handling<
    Infcx: InferCtxtLike<Interner = I>,
    I: Interner,
>(
    infcx: &Infcx,
    ty: I::Ty,
    region: Region<I>,
    u: UniverseIndex,
    assumptions: &Assumptions<I>,
) -> Or<I> {
    use LeafRegionConstraint::*;

    let ty_u = max_universe(infcx, ty);
    let region_u = max_universe(infcx, region);

    if ty_u.max(region_u) != u {
        return Or::new_leaf(PlaceholderTyOutlives(ty, region), NoSpan);
    }

    if infcx.cx().assumptions_on_binders_min_coroutines() {
        let is_satisfied = assumptions.type_outlives.iter().any(|assumption| {
            let Some(OutlivesClause(assumed_ty, assumed_r)) = assumption.no_bound_vars() else {
                return false;
            };
            assumed_ty == ty && regions_outlived_by(assumed_r, assumptions).any(|r| r == region)
        });
        return if is_satisfied {
            Or::new_true()
        } else {
            Or::new_leaf(PlaceholderTyOutlives(ty, region), NoSpan)
        };
    }

    let mut candidates = vec![];

    // There could be `!T: 'region` assumptions in the env even if `!T` is in a
    // smaller universe
    candidates.extend(
        regions_outlived_by_placeholder(ty, assumptions, infcx.cx())
            .map(move |assumption_r| RegionOutlives(assumption_r, region)),
    );

    // We can express `!T: 'region` as `!T: 'r` where `'r: 'region`. This is only necessary
    // if the placeholder type is in a smaller universe as otherwise we know all regions which
    // the placeholder outlives and can just destructure into an OR of RegionOutlives.
    if region_u == u && ty_u < u {
        candidates.extend(
            regions_outliving::<I>(region, assumptions, infcx.cx())
                .filter(|r| max_universe(infcx, *r) < u)
                .map(|r| PlaceholderTyOutlives(ty, r)),
        );
    }

    Or::new(candidates.into_iter().map(|c| And::new([(c, NoSpan)])))
}

#[instrument(level = "debug", skip(infcx), ret)]
fn rewrite_alias_ty_outlives_constraints_in_universe_for_eager_placeholder_handling<
    Infcx: InferCtxtLike<Interner = I>,
    I: Interner,
>(
    infcx: &Infcx,
    bound_outlives: Binder<I, (AliasTy<I>, Region<I>)>,
    u: UniverseIndex,
    assumptions: &Assumptions<I>,
) -> Or<I> {
    use LeafRegionConstraint::*;

    if infcx.cx().assumptions_on_binders_min_coroutines()
        || max_universe(infcx, bound_outlives) != u
    {
        return Or::new_leaf(AliasTyOutlivesViaEnv(bound_outlives), NoSpan);
    }

    let mut candidates = Vec::new();

    // given there can be higher ranked assumptions, e.g. `for<'a> <T as Trait<'a>>::Assoc: 'c`, that
    // means that it's actually *always* possible for an alias outlive to be satisfied in the root universe
    // which means there should *always* be atleast one candidate when destructuring alias outlives.
    //
    // we dont care about this for region outlives as `for<'a> 'a: 'b` can't exist as we don't elaborate
    // higher ranked type outlives assumptions into higher ranked region outlives assumptions. similarly,
    // we don't care about `for<'a> Foo<'a>: 'b` as we always destructure adts into their components and if
    // we dont equivalently elaborate the assumption into assumptions on the adt's components we just drop the
    // assumptions
    //
    // so actually only `for<'a, 'b> Alias<'a>: 'b` and `for<'a> T: 'a` are assumptions we actually need to
    // handle.
    let higher_ranked_candidate_for_outlived_region = |region| {
        let bound_outlives = bound_outlives.map_bound(|(alias, _)| (alias, region));

        let mut replacer = MakeHigherRankederer {
            cx: infcx,
            preexisting_var_count: bound_outlives.bound_vars().len(),
            regions: IndexMap::default(),
            universe: u,
            current_index: DebruijnIndex::ZERO,
        };
        let escaping_outlives = bound_outlives.skip_binder().fold_with(&mut replacer);
        let bound_vars = bound_outlives.bound_vars();
        let bound_vars = bound_vars.iter().chain(
            core::mem::take(&mut replacer.regions)
                .into_iter()
                .map(|(_, bound_region)| BoundVariableKind::Region(bound_region.kind)),
        );
        let bound_outlives = Binder::bind_with_vars(
            escaping_outlives,
            I::BoundVarKinds::from_vars(infcx.cx(), bound_vars),
        );

        // `MakeHigherRankederer` only folds regions. A non-lifetime binder can leave
        // a placeholder type in `u`, so this type-outlives constraint cannot be
        // handled by the region-outlives-only eager placeholder machinery.
        if max_universe(infcx, bound_outlives) == u {
            return Or::new_ambig(NoSpan);
        }

        debug!("higher ranked candidate: {bound_outlives:?}");
        Or::new_leaf(AliasTyOutlivesViaEnv(bound_outlives), NoSpan)
    };

    // We elaborate something like `Alias<'a_u2>: 'b_u2` into alias outlives involving each
    // region which is known to outlive `'b_u2`. So e.g. if `'c_u2: 'b_u2` is known to hold
    // would wind up looking at `Alias<'a_u2>: 'c_u2` as well as `Alias<'a_u2>: 'b_u2`.
    //
    // This is important in two cases. First, if the outliving region is in a lower universe then
    // we've successfully lowered the universe of one of the terms in our alias outlives constraint.
    //
    // Secondly, if it's a region in the current universe *and* it's a region in the components of the
    // alias then we get a less general constraint after replacing with bound vars compared to if we
    // had just replaced the initial region. See `assumptions_on_binders/alias_outlives_with_repeated_placeholder.rs`
    let escaping_r = bound_outlives.skip_binder().1;
    if max_universe(infcx, escaping_r) < u || escaping_r.has_escaping_bound_vars() {
        // we don't know anything about lower universe regions, and we also don't bother
        // looking at the assumptions on the `AliasTyOutlivesViaEnv` binder.
        candidates.push(higher_ranked_candidate_for_outlived_region(escaping_r))
    } else {
        for r in regions_outliving(escaping_r, assumptions, infcx.cx()) {
            candidates.push(higher_ranked_candidate_for_outlived_region(r));
        }
    };

    // Actually look at the assumptions and matching our higher ranked alias outlives goal
    // against potentially higher ranked type outlives assumptions.
    candidates.push(alias_outlives_candidates_from_assumptions(infcx, bound_outlives, assumptions));

    // I'm not convinced our handling here is *complete* so for now
    // let's be conservative and not let alias outlives' cause NoSolution
    // in coherence
    match infcx.typing_mode_raw() {
        TypingMode::Coherence(_) => candidates.push(Or::new_ambig(NoSpan)),
        TypingMode::Typeck { .. }
        | TypingMode::Reflection
        | TypingMode::ErasedNotCoherence { .. }
        | TypingMode::PostTypeckThroughBorrowck { .. }
        | TypingMode::PostBorrowck { .. }
        | TypingMode::PostAnalysis
        | TypingMode::Codegen => (),
    };

    candidates.into_iter().fold(Or::new_false(), |acc, c| Or::build_or(acc, c))
}

/// Returns all regions `r2` for which `r: r2` is known to hold in
/// the universe associated with `assumptions`
pub fn regions_outlived_by<I: Interner>(
    r: Region<I>,
    assumptions: &Assumptions<I>,
) -> impl Iterator<Item = Region<I>> {
    assumptions.region_outlives.reachable_from(r).into_iter().chain([r])
}

/// Returns all regions `r2` for which `r2: r` is known to hold in
/// the universe associated with `assumptions`
pub fn regions_outliving<I: Interner>(
    r: Region<I>,
    assumptions: &Assumptions<I>,
    cx: I,
) -> impl Iterator<Item = Region<I>> {
    assumptions
        .inverse_region_outlives
        .reachable_from(r)
        .into_iter()
        // FIXME(-Zassumptions-on-binders): 'static may have been an input region canonicalized to something else is that important?
        // FIXME(-Zassumptions-on-binders): do we need to adding the reflexive edge here?
        .chain([r, Region::new_static(cx)])
}

/// Returns all regions `r` for which `!t: r` is known to hold in
/// the universe associated with `assumptions`
pub fn regions_outlived_by_placeholder<I: Interner>(
    t: I::Ty,
    assumptions: &Assumptions<I>,
    cx: I,
) -> impl Iterator<Item = Region<I>> {
    match t.kind() {
        TyKind::Placeholder(..) | TyKind::Param(..) => (),
        _ => unreachable!("non-placeholder in `regions_outlived_by_placeholder`: {t:?}"),
    }

    assumptions.type_outlives.iter().flat_map(move |binder| match binder.no_bound_vars() {
        Some(OutlivesClause(ty, r)) => (ty == t).then_some(r),
        None => Some(Region::new_static(cx)),
    })
}

pub struct MakeHigherRankederer<'a, I: Interner, Infcx: InferCtxtLike<Interner = I>> {
    cx: &'a Infcx,
    preexisting_var_count: usize,
    regions: IndexMap<Region<I>, BoundRegion<I>>,
    universe: UniverseIndex,
    current_index: DebruijnIndex,
}

impl<'a, I: Interner, Infcx: InferCtxtLike<Interner = I>> MakeHigherRankederer<'a, I, Infcx> {
    fn existing_var_count(&self) -> usize {
        self.preexisting_var_count + self.regions.len()
    }
}

impl<'a, I: Interner, Infcx: InferCtxtLike<Interner = I>> TypeFolder<I>
    for MakeHigherRankederer<'a, I, Infcx>
{
    fn cx(&self) -> I {
        self.cx.cx()
    }

    fn fold_region(&mut self, r: Region<I>) -> Region<I> {
        let cx = self.cx();

        match r.kind() {
            RegionKind::RePlaceholder(p) if p.universe == self.universe => {
                let existing_var_count = self.existing_var_count();

                let mapped_var = self.regions.entry(r).or_insert(BoundRegion {
                    var: BoundVar::from_usize(existing_var_count),
                    kind: BoundRegionKind::Anon,
                });
                Region::new_bound(cx, self.current_index, *mapped_var)
            }
            RegionKind::ReVar(inf) => {
                let u = self.cx.universe_of_region(inf).unwrap();
                if u == self.universe {
                    let existing_var_count = self.existing_var_count();
                    let mapped_var = self.regions.entry(r).or_insert(BoundRegion {
                        var: BoundVar::from_usize(existing_var_count),
                        kind: BoundRegionKind::Anon,
                    });
                    Region::new_bound(cx, self.current_index, *mapped_var)
                } else {
                    r
                }
            }
            _ => r,
        }
    }

    fn fold_binder<T: TypeFoldable<I>>(&mut self, b: Binder<I, T>) -> Binder<I, T> {
        self.current_index.shift_in(1);
        let b = b.super_fold_with(self);
        self.current_index.shift_out(1);
        b
    }
}

/// Converts an `AliasTyOutlivesViaEnv` constraint into an OR of region outlives constraints by
/// matching the alias against any `Alias: 'a` assumptions. This is somewhat tricky as we have a
/// potentially higher ranked alias being equated with a potentially higher ranked assumption and
/// we don't handle it correctly right now (though it is a somewhat reasonable halfway step).
#[instrument(level = "debug", skip(infcx), ret)]
fn alias_outlives_candidates_from_assumptions<Infcx: InferCtxtLike<Interner = I>, I: Interner>(
    infcx: &Infcx,
    bound_outlives: Binder<I, (AliasTy<I>, Region<I>)>,
    assumptions: &Assumptions<I>,
) -> Or<I> {
    let mut candidates = Vec::new();

    let prev_universe = infcx.universe();

    infcx.enter_forall_with_empty_assumptions(bound_outlives, |(alias, r)| {
        for bound_type_outlives in assumptions.type_outlives.iter() {
            let OutlivesClause(alias2, r2) =
                infcx.instantiate_binder_with_infer(*bound_type_outlives);

            let mut relation = HigherRankedAliasMatcher {
                infcx,
                region_constraints: vec![LeafRegionConstraint::RegionOutlives(r2, r)],
            };

            // FIXME(#155345): Both sides should be rigid in the future.
            // Currently we can't guarantee that.
            if let Ok(_) = relation.relate(
                set_aliases_to_non_rigid(infcx.cx(), alias.to_ty(infcx.cx(), IsRigid::No))
                    .skip_norm_wip(),
                set_aliases_to_non_rigid(infcx.cx(), alias2).skip_norm_wip(),
            ) {
                candidates
                    .push(And::new(relation.region_constraints.into_iter().map(|c| (c, NoSpan))));
            }
        }
    });

    let constraint = RegionConstraint::new_from_or(Or::new(candidates));

    let largest_universe = infcx.universe();
    debug!(?prev_universe, ?largest_universe);

    let canonical_constraint = ((prev_universe.index() + 1)..=largest_universe.index())
        .map(|u| UniverseIndex::from_usize(u))
        .rev()
        .fold(constraint, |constraint, u| {
            eagerly_handle_placeholders_in_universe(infcx, constraint, u)
        });

    canonical_constraint.splatted_and_constraints()
}

struct HigherRankedAliasMatcher<'a, Infcx: InferCtxtLike<Interner = I>, I: Interner> {
    infcx: &'a Infcx,
    region_constraints: Vec<LeafRegionConstraint<I>>,
}

impl<'a, Infcx: InferCtxtLike<Interner = I>, I: Interner> TypeRelation<I>
    for HigherRankedAliasMatcher<'a, Infcx, I>
{
    fn cx(&self) -> I {
        self.infcx.cx()
    }

    fn relate_ty_args(
        &mut self,
        a_ty: I::Ty,
        _b_ty: I::Ty,
        _ty_def_id: I::DefId,
        a_args: I::GenericArgs,
        b_args: I::GenericArgs,
        _mk: impl FnOnce(I::GenericArgs) -> I::Ty,
    ) -> RelateResult<I, I::Ty> {
        rustc_type_ir::relate::relate_args_invariantly(self, a_args, b_args)?;
        Ok(a_ty)
    }

    fn relate_with_variance<T: Relate<I>>(
        &mut self,
        _variance: Variance,
        _info: VarianceDiagInfo<I>,
        a: T,
        b: T,
    ) -> RelateResult<I, T> {
        // FIXME(-Zassumptions-on-binders): bivariance is important for opaque type args so
        // we should actually handle variance in some way here.
        self.relate(a, b)
    }

    fn tys(&mut self, a: I::Ty, b: I::Ty) -> RelateResult<I, I::Ty> {
        rustc_type_ir::relate::structurally_relate_tys(self, a, b)
    }

    fn regions(&mut self, a: Region<I>, b: Region<I>) -> RelateResult<I, Region<I>> {
        if a != b {
            self.region_constraints.push(LeafRegionConstraint::RegionOutlives(a, b));
            self.region_constraints.push(LeafRegionConstraint::RegionOutlives(b, a));
        }
        Ok(a)
    }

    fn consts(&mut self, a: Const<I>, b: Const<I>) -> RelateResult<I, Const<I>> {
        rustc_type_ir::relate::structurally_relate_consts(self, a, b)
    }

    fn binders<T>(&mut self, a: Binder<I, T>, b: Binder<I, T>) -> RelateResult<I, Binder<I, T>>
    where
        T: Relate<I>,
    {
        self.infcx.enter_forall_with_empty_assumptions(a, |a| {
            let u = self.infcx.universe();
            self.infcx.insert_placeholder_assumptions(u, Assumptions::empty());
            let b = self.infcx.instantiate_binder_with_infer(b);
            self.relate(a, b)
        })?;

        self.infcx.enter_forall_with_empty_assumptions(b, |b| {
            let u = self.infcx.universe();
            self.infcx.insert_placeholder_assumptions(u, Assumptions::empty());
            let a = self.infcx.instantiate_binder_with_infer(a);
            self.relate(a, b)
        })?;

        Ok(a)
    }
}
