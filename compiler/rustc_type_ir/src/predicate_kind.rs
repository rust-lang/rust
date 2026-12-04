use std::fmt;

use derive_where::derive_where;
#[cfg(feature = "nightly")]
use rustc_macros::{Decodable_NoContext, Encodable_NoContext, StableHash_NoContext};
use rustc_type_ir_macros::{GenericTypeVisitable, TypeFoldable_Generic, TypeVisitable_Generic};

use crate::inherent::*;
use crate::{self as ty, Binder, Const, Interner, Region, Upcast};

/// A clause is something that can appear in where bounds or be inferred
/// by implied bounds.
#[derive_where(Clone, Copy, Hash, PartialEq; I: Interner)]
#[derive(TypeVisitable_Generic, GenericTypeVisitable, TypeFoldable_Generic)]
#[cfg_attr(
    feature = "nightly",
    derive(Encodable_NoContext, Decodable_NoContext, StableHash_NoContext)
)]
pub enum ClauseKind<I: Interner> {
    /// Corresponds to `where Foo: Bar<A, B, C>`. `Foo` here would be
    /// the `Self` type of the trait reference and `A`, `B`, and `C`
    /// would be the type parameters.
    Trait(ty::TraitClause<I>),

    /// `where 'a: 'r`
    RegionOutlives(ty::OutlivesClause<I, Region<I>>),

    /// `where T: 'r`
    TypeOutlives(ty::OutlivesClause<I, I::Ty>),

    /// `where <T as TraitRef>::Name == X`, approximately.
    /// See the `ProjectionClause` struct for details.
    Projection(ty::ProjectionClause<I>),

    /// Ensures that a const generic argument to a parameter `const N: u8`
    /// is of type `u8`.
    ConstArgHasType(Const<I>, I::Ty),

    /// No syntax: `T` well-formed.
    WellFormed(I::Term),

    /// Constant initializer must evaluate successfully.
    ConstEvaluatable(Const<I>),

    /// Enforces the constness of the clause we're calling. Like a projection
    /// goal from a where clause, it's always going to be paired with a
    /// corresponding trait clause; this just enforces the *constness* of that
    /// implementation.
    HostEffect(ty::HostEffectClause<I>),

    /// Support marking impl as unstable.
    UnstableFeature(
        #[type_foldable(identity)]
        #[type_visitable(ignore)]
        I::Symbol,
    ),

    /// You never have to deal with this. It's an implementation detail of how ParamEnvs are stored.
    /// It represents a couple of very simple, super common clauses as a bitset, and gets interned
    /// as one. This variant is created behind the scenes, when constructing a ParamEnv, but when
    /// iterating over a `ParamEnv` these are flattened out and reified into their corresponding
    /// real clauses.
    ///
    /// There's some complexity surrounding these clauses in `TypeFoldable` and `TypeVisitable`,
    /// to make sure that there these bitsets are also properly reified.
    CompressedTrait(ty::CompressedTraitClause<I>),
}

impl<I: Interner> Eq for ClauseKind<I> {}

#[derive_where(Clone, Copy, Hash, PartialEq; I: Interner)]
#[derive(TypeVisitable_Generic, GenericTypeVisitable, TypeFoldable_Generic)]
#[cfg_attr(
    feature = "nightly",
    derive(Encodable_NoContext, Decodable_NoContext, StableHash_NoContext)
)]
pub enum PredicateKind<I: Interner> {
    /// Prove a clause
    Clause(ClauseKind<I>),

    /// Trait must be dyn-compatible.
    DynCompatible(I::TraitId),

    /// `T1 <: T2`
    ///
    /// This obligation is created most often when we have two
    /// unresolved type variables and hence don't have enough
    /// information to process the subtyping obligation yet.
    Subtype(ty::SubtypePredicate<I>),

    /// `T1` coerced to `T2`
    ///
    /// Like a subtyping obligation, this is created most often
    /// when we have two unresolved type variables and hence
    /// don't have enough information to process the coercion
    /// obligation yet. At the moment, we actually process coercions
    /// very much like subtyping and don't handle the full coercion
    /// logic.
    Coerce(ty::CoercePredicate<I>),

    /// Constants must be equal. The first component is the const that is expected.
    ConstEquate(Const<I>, Const<I>),

    /// A marker predicate that is always ambiguous.
    /// Used for coherence to mark opaque types as possibly equal to each other but ambiguous.
    Ambiguous,

    /// This should only be used inside of the new solver for `AliasRelate` and expects
    /// the `term` to be always be an unconstrained inference variable. It is used to
    /// normalize `alias` as much as possible. In case the alias is rigid - i.e. it cannot
    /// be normalized in the current environment - this constrains `term` to be equal to
    /// the alias itself.
    ///
    /// It is likely more useful to think of this as a function `select_assoc_candidate(alias)`,
    /// whose return value is written into `term`.
    SelectAssocCandidate(ty::SelectAssocCandidate<I>),
}

impl<I: Interner> Eq for PredicateKind<I> {}

impl<I: Interner> fmt::Debug for ClauseKind<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClauseKind::ConstArgHasType(ct, ty) => write!(f, "ConstArgHasType({ct:?}, {ty:?})"),
            ClauseKind::HostEffect(data) => data.fmt(f),
            ClauseKind::Trait(a) => a.fmt(f),
            ClauseKind::RegionOutlives(pair) => pair.fmt(f),
            ClauseKind::TypeOutlives(pair) => pair.fmt(f),
            ClauseKind::Projection(pair) => pair.fmt(f),
            ClauseKind::WellFormed(data) => write!(f, "WellFormed({data:?})"),
            ClauseKind::ConstEvaluatable(ct) => {
                write!(f, "ConstEvaluatable({ct:?})")
            }
            ClauseKind::UnstableFeature(feature_name) => {
                write!(f, "UnstableFeature({feature_name:?})")
            }
            ClauseKind::CompressedTrait(c) => {
                write!(f, "CompressedTrait({c:?})")
            }
        }
    }
}

impl<I: Interner> fmt::Debug for PredicateKind<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PredicateKind::Clause(a) => a.fmt(f),
            PredicateKind::Subtype(pair) => pair.fmt(f),
            PredicateKind::Coerce(pair) => pair.fmt(f),
            PredicateKind::DynCompatible(trait_def_id) => {
                write!(f, "DynCompatible({trait_def_id:?})")
            }
            PredicateKind::ConstEquate(c1, c2) => write!(f, "ConstEquate({c1:?}, {c2:?})"),
            PredicateKind::Ambiguous => write!(f, "Ambiguous"),
            PredicateKind::SelectAssocCandidate(p) => p.fmt(f),
        }
    }
}

#[derive_where(Clone, Copy, Debug; I: Interner)]
pub enum MaybeInternedClause<I: Interner> {
    Interned(I::Clause),
    Uninterned(Binder<I, ClauseKind<I>>),
}

impl<I: Interner> MaybeInternedClause<I> {
    pub fn try_reuse(new: Binder<I, ClauseKind<I>>, orig: I::Clause) -> Self {
        if new == orig.kind() { Self::Interned(orig) } else { Self::Uninterned(new) }
    }

    pub fn kind(self) -> Binder<I, ClauseKind<I>> {
        match self {
            MaybeInternedClause::Interned(clause) => clause.kind(),
            MaybeInternedClause::Uninterned(kind) => kind,
        }
    }

    pub fn interned(self, cx: I) -> I::Clause {
        match self {
            MaybeInternedClause::Interned(i) => i,
            MaybeInternedClause::Uninterned(kind) => kind.upcast(cx),
        }
    }

    pub fn as_predicate(self) -> MaybeInternedPredicate<I> {
        match self {
            MaybeInternedClause::Interned(i) => MaybeInternedPredicate::Interned(i.as_predicate()),
            MaybeInternedClause::Uninterned(binder) => {
                MaybeInternedPredicate::Uninterned(binder.map_bound(PredicateKind::Clause))
            }
        }
    }
}

#[derive_where(Clone, Copy, Debug; I: Interner)]
pub enum MaybeInternedPredicate<I: Interner> {
    Interned(I::Predicate),
    Uninterned(Binder<I, PredicateKind<I>>),
}

impl<I: Interner> MaybeInternedPredicate<I> {
    pub fn try_reuse(new: Binder<I, PredicateKind<I>>, orig: I::Predicate) -> Self {
        if new == orig.kind() { Self::Interned(orig) } else { Self::Uninterned(new) }
    }

    pub fn kind(self) -> Binder<I, PredicateKind<I>> {
        match self {
            MaybeInternedPredicate::Interned(clause) => clause.kind(),
            MaybeInternedPredicate::Uninterned(kind) => kind,
        }
    }

    pub fn interned(self, cx: I) -> I::Predicate {
        match self {
            MaybeInternedPredicate::Interned(i) => i,
            MaybeInternedPredicate::Uninterned(kind) => kind.upcast(cx),
        }
    }

    pub fn as_clause(self) -> Option<MaybeInternedClause<I>> {
        match self {
            MaybeInternedPredicate::Interned(i) => i.as_clause().map(MaybeInternedClause::Interned),
            MaybeInternedPredicate::Uninterned(binder) => binder
                .map_bound(|p| match p {
                    PredicateKind::Clause(c) => Some(c),
                    _ => None,
                })
                .transpose()
                .map(MaybeInternedClause::Uninterned),
        }
    }
}
