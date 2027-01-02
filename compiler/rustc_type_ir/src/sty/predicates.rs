use std::fmt;

use derive_where::derive_where;
#[cfg(feature = "nightly")]
use rustc_macros::StableHash_NoContext;
use rustc_type_ir_macros::{GenericTypeVisitable, Lift_Generic};

use crate::inherent::*;
use crate::intern::Interned as _;
use crate::{
    Binder, ClauseKind, DebruijnIndex, EarlyBinder, FallibleTypeFolder, Flags, HostEffectClause,
    Interner, OutlivesClause, PredicateKind, PredicateProxy, ProjectionClause, Region,
    SelectAssocCandidate, TraitClause, TraitRef, TypeFlags, TypeFoldable, TypeFolder,
    TypeSuperFoldable, TypeSuperVisitable, TypeVisitable, TypeVisitor, Upcast, UpcastFrom,
    shift_bound_var_indices,
};

/// A statement that can be proven by a trait solver.
#[derive_where(Clone, Copy, PartialEq, Eq, Hash; I: Interner)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
#[cfg_attr(feature = "nightly", lint::pass_by_value)]
#[derive(GenericTypeVisitable, Lift_Generic)]
pub struct Predicate<I: Interner>(pub I::InternedPredicateKind);

impl<I: Interner> Predicate<I> {
    #[inline]
    pub fn new(interner: I, kind: Binder<I, PredicateKind<I>>) -> Self {
        interner.intern_predicate(kind)
    }

    #[inline]
    pub fn kind(self) -> Binder<I, PredicateKind<I>> {
        self.0.get().internee
    }

    /// Matches a `PredicateKind::Clause` and turns it into a `Clause`.
    #[inline]
    pub fn as_clause(self) -> Option<Clause<I>> {
        match self.kind().skip_binder() {
            PredicateKind::Clause(_) => Some(Clause(self)),
            _ => None,
        }
    }

    /// Assert that this predicate is a clause.
    #[inline]
    pub fn expect_clause(self) -> Clause<I> {
        match self.as_clause() {
            Some(clause) => clause,
            None => panic!("{self:?} is not a clause"),
        }
    }

    /// Flips the polarity of a trait predicate.
    ///
    /// Given `T: Trait`, returns `T: !Trait`, and vice versa.
    pub fn flip_polarity(self, interner: I) -> Option<Self> {
        let kind = self
            .kind()
            .map_bound(|kind| match kind {
                PredicateKind::Clause(ClauseKind::Trait(TraitClause { trait_ref, polarity })) => {
                    Some(PredicateKind::Clause(ClauseKind::Trait(TraitClause {
                        trait_ref,
                        polarity: polarity.flip(),
                    })))
                }

                _ => None,
            })
            .transpose()?;

        Some(Self::new(interner, kind))
    }

    pub fn as_trait_clause(self) -> Option<Binder<I, TraitClause<I>>> {
        let predicate = self.kind();
        match predicate.skip_binder() {
            PredicateKind::Clause(ClauseKind::Trait(trait_clause)) => {
                Some(predicate.rebind(trait_clause))
            }
            _ => None,
        }
    }

    pub fn as_projection_clause(self) -> Option<Binder<I, ProjectionClause<I>>> {
        let predicate = self.kind();
        match predicate.skip_binder() {
            PredicateKind::Clause(ClauseKind::Projection(projection_clause)) => {
                Some(predicate.rebind(projection_clause))
            }
            _ => None,
        }
    }

    /// Whether this predicate can be soundly normalized.
    ///
    /// Wf predicates must not be normalized, as normalization
    /// can remove required bounds which would cause us to
    /// unsoundly accept some programs. See #91068.
    #[inline]
    pub fn allow_normalization(self) -> bool {
        match self.kind().skip_binder() {
            PredicateKind::Clause(ClauseKind::WellFormed(_)) => false,

            PredicateKind::Clause(ClauseKind::Trait(_))
            | PredicateKind::Clause(ClauseKind::HostEffect(..))
            | PredicateKind::Clause(ClauseKind::RegionOutlives(_))
            | PredicateKind::Clause(ClauseKind::TypeOutlives(_))
            | PredicateKind::Clause(ClauseKind::Projection(_))
            | PredicateKind::Clause(ClauseKind::ConstArgHasType(..))
            | PredicateKind::Clause(ClauseKind::UnstableFeature(_))
            | PredicateKind::DynCompatible(_)
            | PredicateKind::Subtype(_)
            | PredicateKind::Coerce(_)
            | PredicateKind::Clause(ClauseKind::ConstEvaluatable(_))
            | PredicateKind::ConstEquate(_, _)
            | PredicateKind::SelectAssocCandidate(..)
            | PredicateKind::Ambiguous => true,
            PredicateKind::Clause(ClauseKind::CompressedTrait(_)) => unreachable!(),
        }
    }
}

impl<I: Interner> fmt::Debug for Predicate<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind().fmt(f)
    }
}

impl<I: Interner> Flags for Predicate<I> {
    #[inline]
    fn flags(&self) -> TypeFlags {
        self.0.get().flags
    }

    #[inline]
    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        self.0.get().outer_exclusive_binder
    }
}

impl<I: Interner> IntoKind for Predicate<I> {
    type Kind = Binder<I, PredicateKind<I>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.kind()
    }
}

/// A predicate which can be assumed by the trait solver.
///
/// Uses the same interned representation as `Predicate`, but only for
/// predicates of kind `PredicateKind::Clause`.
#[derive_where(Clone, Copy, PartialEq, Eq, Hash; I: Interner)]
#[cfg_attr(feature = "nightly", derive(StableHash_NoContext))]
#[cfg_attr(feature = "nightly", lint::pass_by_value)]
#[derive(GenericTypeVisitable, Lift_Generic)]
pub struct Clause<I: Interner>(Predicate<I>);

impl<I: Interner> Clause<I> {
    #[inline]
    pub fn as_predicate(self) -> Predicate<I> {
        self.0
    }

    #[inline]
    pub fn kind(self) -> Binder<I, ClauseKind<I>> {
        // Outline the unreachable! call to make the happy path faster.
        // see: https://github.com/rust-lang/rust/pull/163657#issuecomment-5956974964
        #[cold]
        #[inline(never)]
        fn unreachable_inner() -> ! {
            unreachable!()
        }

        self.0.kind().map_bound_no_validate_bound_vars(|kind| match kind {
            PredicateKind::Clause(clause) => clause,
            _ => unreachable_inner(),
        })
    }

    pub fn as_trait_clause(self) -> Option<Binder<I, TraitClause<I>>> {
        let clause = self.kind();
        if let ClauseKind::Trait(trait_clause) = clause.skip_binder() {
            Some(clause.rebind(trait_clause))
        } else {
            None
        }
    }

    pub fn as_projection_clause(self) -> Option<Binder<I, ProjectionClause<I>>> {
        let clause = self.kind();
        if let ClauseKind::Projection(projection_clause) = clause.skip_binder() {
            Some(clause.rebind(projection_clause))
        } else {
            None
        }
    }

    pub fn as_type_outlives_clause(self) -> Option<Binder<I, OutlivesClause<I, I::Ty>>> {
        let clause = self.kind();
        if let ClauseKind::TypeOutlives(outlives) = clause.skip_binder() {
            Some(clause.rebind(outlives))
        } else {
            None
        }
    }

    pub fn as_region_outlives_clause(self) -> Option<Binder<I, OutlivesClause<I, Region<I>>>> {
        let clause = self.kind();
        if let ClauseKind::RegionOutlives(outlives) = clause.skip_binder() {
            Some(clause.rebind(outlives))
        } else {
            None
        }
    }

    pub fn as_host_effect_clause(self) -> Option<Binder<I, HostEffectClause<I>>> {
        let clause = self.kind();
        if let ClauseKind::HostEffect(host_effect) = clause.skip_binder() {
            Some(clause.rebind(host_effect))
        } else {
            None
        }
    }
}

impl<I: Interner> fmt::Debug for Clause<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.kind().fmt(f)
    }
}

impl<I: Interner> Flags for Clause<I> {
    #[inline]
    fn flags(&self) -> TypeFlags {
        self.0.flags()
    }

    #[inline]
    fn outer_exclusive_binder(&self) -> DebruijnIndex {
        self.0.outer_exclusive_binder()
    }
}

impl<I: Interner> IntoKind for Clause<I> {
    type Kind = Binder<I, ClauseKind<I>>;

    #[inline]
    fn kind(self) -> Self::Kind {
        self.kind()
    }
}

impl<I: Interner> UpcastFrom<I, PredicateKind<I>> for Predicate<I> {
    fn upcast_from(from: PredicateKind<I>, interner: I) -> Self {
        Self::new(interner, Binder::dummy(from))
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, PredicateKind<I>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, PredicateKind<I>>, interner: I) -> Self {
        Self::new(interner, from)
    }
}

impl<I: Interner> UpcastFrom<I, ClauseKind<I>> for Predicate<I> {
    fn upcast_from(from: ClauseKind<I>, interner: I) -> Self {
        Self::new(interner, Binder::dummy(PredicateKind::Clause(from)))
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, ClauseKind<I>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, ClauseKind<I>>, interner: I) -> Self {
        Self::new(interner, from.map_bound(PredicateKind::Clause))
    }
}

impl<I: Interner> UpcastFrom<I, Clause<I>> for Predicate<I> {
    fn upcast_from(from: Clause<I>, _interner: I) -> Self {
        from.as_predicate()
    }
}

impl<I: Interner> UpcastFrom<I, ClauseKind<I>> for Clause<I> {
    fn upcast_from(from: ClauseKind<I>, interner: I) -> Self {
        Predicate::new(interner, Binder::dummy(PredicateKind::Clause(from))).expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, ClauseKind<I>>> for Clause<I> {
    fn upcast_from(from: Binder<I, ClauseKind<I>>, interner: I) -> Self {
        Predicate::new(interner, from.map_bound(PredicateKind::Clause)).expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, TraitRef<I>> for Predicate<I> {
    fn upcast_from(from: TraitRef<I>, interner: I) -> Self {
        let trait_clause: TraitClause<I> = from.upcast(interner);
        PredicateKind::Clause(ClauseKind::Trait(trait_clause)).upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, TraitRef<I>> for Clause<I> {
    fn upcast_from(from: TraitRef<I>, interner: I) -> Self {
        let predicate: Predicate<I> = from.upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, TraitRef<I>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, TraitRef<I>>, interner: I) -> Self {
        let trait_clause: Binder<I, TraitClause<I>> = from.upcast(interner);
        trait_clause.upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, TraitRef<I>>> for Clause<I> {
    fn upcast_from(from: Binder<I, TraitRef<I>>, interner: I) -> Self {
        let predicate: Predicate<I> = from.upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, TraitClause<I>> for Predicate<I> {
    fn upcast_from(from: TraitClause<I>, interner: I) -> Self {
        PredicateKind::Clause(ClauseKind::Trait(from)).upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, TraitClause<I>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, TraitClause<I>>, interner: I) -> Self {
        from.map_bound_no_validate_bound_vars(|trait_clause| {
            PredicateKind::Clause(ClauseKind::Trait(trait_clause))
        })
        .upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, TraitClause<I>> for Clause<I> {
    fn upcast_from(from: TraitClause<I>, interner: I) -> Self {
        let predicate: Predicate<I> = from.upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, TraitClause<I>>> for Clause<I> {
    fn upcast_from(from: Binder<I, TraitClause<I>>, interner: I) -> Self {
        let predicate: Predicate<I> = from.upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, OutlivesClause<I, Region<I>>> for Predicate<I> {
    fn upcast_from(from: OutlivesClause<I, Region<I>>, interner: I) -> Self {
        ClauseKind::RegionOutlives(from).upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, OutlivesClause<I, Region<I>>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, OutlivesClause<I, Region<I>>>, interner: I) -> Self {
        from.map_bound(ClauseKind::RegionOutlives).upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, ProjectionClause<I>> for Predicate<I> {
    fn upcast_from(from: ProjectionClause<I>, interner: I) -> Self {
        PredicateKind::Clause(ClauseKind::Projection(from)).upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, ProjectionClause<I>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, ProjectionClause<I>>, interner: I) -> Self {
        from.map_bound(|projection| PredicateKind::Clause(ClauseKind::Projection(projection)))
            .upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, ProjectionClause<I>> for Clause<I> {
    fn upcast_from(from: ProjectionClause<I>, interner: I) -> Self {
        let predicate: Predicate<I> = from.upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, ProjectionClause<I>>> for Clause<I> {
    fn upcast_from(from: Binder<I, ProjectionClause<I>>, interner: I) -> Self {
        let predicate: Predicate<I> = from.upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, HostEffectClause<I>>> for Predicate<I> {
    fn upcast_from(from: Binder<I, HostEffectClause<I>>, interner: I) -> Self {
        from.map_bound(ClauseKind::HostEffect).upcast(interner)
    }
}

impl<I: Interner> UpcastFrom<I, Binder<I, HostEffectClause<I>>> for Clause<I> {
    fn upcast_from(from: Binder<I, HostEffectClause<I>>, interner: I) -> Self {
        let predicate: Predicate<I> = from.map_bound(ClauseKind::HostEffect).upcast(interner);
        predicate.expect_clause()
    }
}

impl<I: Interner> UpcastFrom<I, SelectAssocCandidate<I>> for Predicate<I> {
    fn upcast_from(from: SelectAssocCandidate<I>, interner: I) -> Self {
        PredicateKind::SelectAssocCandidate(from).upcast(interner)
    }
}

impl<I: Interner> TypeFoldable<I> for Predicate<I> {
    fn try_fold_with<F: FallibleTypeFolder<I>>(self, folder: &mut F) -> Result<Self, F::Error> {
        folder.try_fold_predicate(self)
    }

    // FIXME(fmease): Questionable.
    // Manually implementing this for perf reasons.
    fn fold_with<F: crate::TypeFolder<I>>(self, folder: &mut F) -> Self {
        folder.fold_predicate(self)
    }
}

impl<I: Interner> TypeVisitable<I> for Predicate<I> {
    fn visit_with<V: TypeVisitor<I>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_predicate(*self)
    }
}

impl<I: Interner> TypeSuperFoldable<I> for Predicate<I> {
    fn try_super_fold_with<F: FallibleTypeFolder<I>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        // This method looks different to `Ty::try_super_fold_with` and `Const::super_fold_with`.
        // Why is that? `PredicateKind` provides little scope for optimized folding, unlike
        // `TyKind` and `ConstKind` (which have common variants that don't require recursive
        // `fold_with` calls on their fields). So we just derive the `TypeFoldable` impl for
        // `PredicateKind` and call it here because the derived code is as fast as hand-written
        // code would be.
        let new = self.kind().try_fold_with(folder)?;

        if new == self.kind() { Ok(self) } else { Ok(Self::new(folder.cx(), new)) }
    }

    // Manually implementing this for perf reasons.
    fn super_fold_with<F: TypeFolder<I>>(self, folder: &mut F) -> Self {
        // See comment in `Predicate::try_super_fold_with`.
        let new = self.kind().fold_with(folder);

        if new == self.kind() { self } else { Self::new(folder.cx(), new) }
    }
}

impl<I: Interner> TypeSuperVisitable<I> for Predicate<I> {
    fn super_visit_with<V: TypeVisitor<I>>(&self, visitor: &mut V) -> V::Result {
        // See comment in `Predicate::try_super_fold_with`.
        self.kind().visit_with(visitor)
    }
}

impl<I: Interner> PredicateProxy<I> for Predicate<I> {
    fn allow_normalization(&self) -> bool {
        (*self).allow_normalization()
    }

    fn clause_kind_unchecked(&self) -> Option<Binder<I, ClauseKind<I>>> {
        self.as_clause().map(Clause::kind)
    }

    fn map_projection(
        self,
        cx: I,
        f: impl FnOnce(Binder<I, ProjectionClause<I>>) -> Binder<I, ProjectionClause<I>>,
    ) -> Option<Self> {
        self.as_projection_clause().map(|projection| f(projection).upcast(cx))
    }
}

impl<I: Interner> TypeFoldable<I> for Clause<I> {
    fn try_fold_with<F: FallibleTypeFolder<I>>(self, folder: &mut F) -> Result<Self, F::Error> {
        folder.try_fold_predicate(self)
    }

    // FIXME(fmease): Questionable.
    // Manually implementing this for perf reasons.
    fn fold_with<F: crate::TypeFolder<I>>(self, folder: &mut F) -> Self {
        folder.fold_predicate(self)
    }
}

impl<I: Interner> TypeVisitable<I> for Clause<I> {
    fn visit_with<V: TypeVisitor<I>>(&self, visitor: &mut V) -> V::Result {
        visitor.visit_predicate(self.as_predicate())
    }
}

impl<I: Interner> TypeSuperFoldable<I> for Clause<I> {
    fn try_super_fold_with<F: FallibleTypeFolder<I>>(
        self,
        folder: &mut F,
    ) -> Result<Self, F::Error> {
        self.as_predicate().try_super_fold_with(folder).map(Predicate::expect_clause)
    }

    // Manually implementing this for perf reasons.
    fn super_fold_with<F: TypeFolder<I>>(self, folder: &mut F) -> Self {
        self.as_predicate().super_fold_with(folder).expect_clause()
    }
}

impl<I: Interner> TypeSuperVisitable<I> for Clause<I> {
    fn super_visit_with<V: TypeVisitor<I>>(&self, visitor: &mut V) -> V::Result {
        self.as_predicate().super_visit_with(visitor)
    }
}

impl<I: Interner> PredicateProxy<I> for Clause<I> {
    fn allow_normalization(&self) -> bool {
        self.as_predicate().allow_normalization()
    }

    fn clause_kind_unchecked(&self) -> Option<Binder<I, ClauseKind<I>>> {
        Some(self.kind())
    }

    fn map_projection(
        self,
        cx: I,
        f: impl FnOnce(Binder<I, ProjectionClause<I>>) -> Binder<I, ProjectionClause<I>>,
    ) -> Option<Self> {
        self.as_projection_clause().map(|projection| f(projection).upcast(cx))
    }
}

impl<I: Interner> Clause<I> {
    /// Performs a instantiation suitable for going from a
    /// poly-trait-ref to supertraits that must hold if that
    /// poly-trait-ref holds. This is slightly different from a normal
    /// instantiation in terms of what happens with bound regions. See
    /// lengthy comment below for details.
    pub fn instantiate_supertrait(self, cx: I, trait_ref: Binder<I, TraitRef<I>>) -> Self {
        // The interaction between HRTB and supertraits is not entirely
        // obvious. Let me walk you (and myself) through an example.
        //
        // Let's start with an easy case. Consider two traits:
        //
        //     trait Foo<'a>: Bar<'a,'a> { }
        //     trait Bar<'b,'c> { }
        //
        // Now, if we have a trait reference `for<'x> T: Foo<'x>`, then
        // we can deduce that `for<'x> T: Bar<'x,'x>`. Basically, if we
        // knew that `Foo<'x>` (for any 'x) then we also know that
        // `Bar<'x,'x>` (for any 'x). This more-or-less falls out from
        // normal instantiation.
        //
        // In terms of why this is sound, the idea is that whenever there
        // is an impl of `T:Foo<'a>`, it must show that `T:Bar<'a,'a>`
        // holds. So if there is an impl of `T:Foo<'a>` that applies to
        // all `'a`, then we must know that `T:Bar<'a,'a>` holds for all
        // `'a`.
        //
        // Another example to be careful of is this:
        //
        //     trait Foo1<'a>: for<'b> Bar1<'a,'b> { }
        //     trait Bar1<'b,'c> { }
        //
        // Here, if we have `for<'x> T: Foo1<'x>`, then what do we know?
        // The answer is that we know `for<'x,'b> T: Bar1<'x,'b>`. The
        // reason is similar to the previous example: any impl of
        // `T:Foo1<'x>` must show that `for<'b> T: Bar1<'x, 'b>`. So
        // basically we would want to collapse the bound lifetimes from
        // the input (`trait_ref`) and the supertraits.
        //
        // To achieve this in practice is fairly straightforward. Let's
        // consider the more complicated scenario:
        //
        // - We start out with `for<'x> T: Foo1<'x>`. In this case, `'x`
        //   has a De Bruijn index of 1. We want to produce `for<'x,'b> T: Bar1<'x,'b>`,
        //   where both `'x` and `'b` would have a DB index of 1.
        //   The instantiation from the input trait-ref is therefore going to be
        //   `'a => 'x` (where `'x` has a DB index of 1).
        // - The supertrait-ref is `for<'b> Bar1<'a,'b>`, where `'a` is an
        //   early-bound parameter and `'b` is a late-bound parameter with a
        //   DB index of 1.
        // - If we replace `'a` with `'x` from the input, it too will have
        //   a DB index of 1, and thus we'll have `for<'x,'b> Bar1<'x,'b>`
        //   just as we wanted.
        //
        // There is only one catch. If we just apply the instantiation `'a
        // => 'x` to `for<'b> Bar1<'a,'b>`, the instantiation code will
        // adjust the DB index because we instantiating into a binder (it
        // tries to be so smart...) resulting in `for<'x> for<'b>
        // Bar1<'x,'b>` (we have no syntax for this, so use your
        // imagination). Basically the 'x will have DB index of 2 and 'b
        // will have DB index of 1. Not quite what we want. So we apply
        // the instantiation to the *contents* of the trait reference,
        // rather than the trait reference itself (put another way, the
        // instantiation code expects equal binding levels in the values
        // from the instantiation and the value being instantiated into, and
        // this trick achieves that).

        // Working through the second example:
        // trait_ref: for<'x> T: Foo1<'^0.0>; args: [T, '^0.0]
        // predicate: for<'b> Self: Bar1<'a, '^0.0>; args: [Self, 'a, '^0.0]
        // We want to end up with:
        //     for<'x, 'b> T: Bar1<'^0.0, '^0.1>
        // To do this:
        // 1) We must shift all bound vars in predicate by the length
        //    of trait ref's bound vars. So, we would end up with predicate like
        //    Self: Bar1<'a, '^0.1>
        // 2) We can then apply the trait args to this, ending up with
        //    T: Bar1<'^0.0, '^0.1>
        // 3) Finally, to create the final bound vars, we concatenate the bound
        //    vars of the trait ref with those of the predicate:
        //    ['x, 'b]
        let bound_pred = self.kind();
        let pred_bound_vars = bound_pred.bound_vars();
        let trait_bound_vars = trait_ref.bound_vars();

        let shifted_pred =
            shift_bound_var_indices(cx, trait_bound_vars.len(), bound_pred.skip_binder());

        let new = EarlyBinder::bind(cx, shifted_pred)
            .instantiate(cx, trait_ref.skip_binder().args)
            .skip_norm_wip();

        let bound_vars =
            I::BoundVarKinds::from_vars(cx, trait_bound_vars.iter().chain(pred_bound_vars.iter()));

        let new_kind = Binder::bind_with_vars(PredicateKind::Clause(new), bound_vars);
        let old_predicate = self.as_predicate();

        if old_predicate.kind() == new_kind {
            self
        } else {
            Predicate::new(cx, new_kind).expect_clause()
        }
    }
}
