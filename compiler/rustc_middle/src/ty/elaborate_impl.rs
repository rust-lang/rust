use rustc_span::Span;
use rustc_type_ir::elaborate::Elaboratable;

use crate::ty::predicate::{MaybeInternedClause, MaybeInternedPredicate};
use crate::ty::{self, TyCtxt};

impl<'tcx> Elaboratable<TyCtxt<'tcx>> for ty::Clause<'tcx> {
    type MaybeInterned = MaybeInternedClause<'tcx>;

    fn predicate(&self) -> ty::Predicate<'tcx> {
        self.as_predicate()
    }

    fn child(&self, clause: MaybeInternedClause<'tcx>) -> Self::MaybeInterned {
        clause
    }

    fn child_with_derived_cause(
        &self,
        clause: MaybeInternedClause<'tcx>,
        _span: Span,
        _parent_trait_pred: ty::PolyTraitClause<'tcx>,
        _index: usize,
    ) -> Self::MaybeInterned {
        clause
    }

    fn interned(tcx: TyCtxt<'tcx>, maybe_interned: Self::MaybeInterned) -> Self {
        maybe_interned.interned(tcx)
    }

    fn into_maybe_interned(self) -> Self::MaybeInterned {
        ty::MaybeInternedClause::Interned(self)
    }

    fn maybe_interned_predicate(
        maybe_interned: &Self::MaybeInterned,
    ) -> MaybeInternedPredicate<'tcx> {
        maybe_interned.as_predicate()
    }
}

impl<'tcx> Elaboratable<TyCtxt<'tcx>> for ty::Predicate<'tcx> {
    type MaybeInterned = MaybeInternedPredicate<'tcx>;

    fn predicate(&self) -> ty::Predicate<'tcx> {
        *self
    }

    fn child(&self, clause: MaybeInternedClause<'tcx>) -> Self::MaybeInterned {
        clause.as_predicate()
    }

    fn child_with_derived_cause(
        &self,
        clause: MaybeInternedClause<'tcx>,
        _span: Span,
        _parent_trait_pred: ty::PolyTraitClause<'tcx>,
        _index: usize,
    ) -> Self::MaybeInterned {
        clause.as_predicate()
    }

    fn interned(tcx: TyCtxt<'tcx>, maybe_interned: Self::MaybeInterned) -> Self {
        maybe_interned.interned(tcx)
    }

    fn into_maybe_interned(self) -> Self::MaybeInterned {
        MaybeInternedPredicate::Interned(self)
    }

    fn maybe_interned_predicate(
        maybe_interned: &Self::MaybeInterned,
    ) -> MaybeInternedPredicate<'tcx> {
        *maybe_interned
    }
}

impl<'tcx> Elaboratable<TyCtxt<'tcx>> for (ty::Predicate<'tcx>, Span) {
    type MaybeInterned = (MaybeInternedPredicate<'tcx>, Span);

    fn predicate(&self) -> ty::Predicate<'tcx> {
        self.0
    }

    fn child(&self, clause: MaybeInternedClause<'tcx>) -> Self::MaybeInterned {
        (clause.as_predicate(), self.1)
    }

    fn child_with_derived_cause(
        &self,
        clause: MaybeInternedClause<'tcx>,
        _span: Span,
        _parent_trait_pred: ty::PolyTraitClause<'tcx>,
        _index: usize,
    ) -> Self::MaybeInterned {
        (clause.as_predicate(), self.1)
    }

    fn interned(tcx: TyCtxt<'tcx>, (maybe_interned, span): Self::MaybeInterned) -> Self {
        (maybe_interned.interned(tcx), span)
    }

    fn into_maybe_interned(self) -> Self::MaybeInterned {
        (MaybeInternedPredicate::Interned(self.0), self.1)
    }

    fn maybe_interned_predicate(
        maybe_interned: &Self::MaybeInterned,
    ) -> MaybeInternedPredicate<'tcx> {
        maybe_interned.0
    }
}

impl<'tcx> Elaboratable<TyCtxt<'tcx>> for (ty::Clause<'tcx>, Span) {
    type MaybeInterned = (MaybeInternedClause<'tcx>, Span);

    fn predicate(&self) -> ty::Predicate<'tcx> {
        self.0.as_predicate()
    }

    fn child(&self, clause: MaybeInternedClause<'tcx>) -> Self::MaybeInterned {
        (clause, self.1)
    }

    fn child_with_derived_cause(
        &self,
        clause: MaybeInternedClause<'tcx>,
        _span: Span,
        _parent_trait_pred: ty::PolyTraitClause<'tcx>,
        _index: usize,
    ) -> Self::MaybeInterned {
        (clause, self.1)
    }

    fn interned(tcx: TyCtxt<'tcx>, (maybe_interned, span): Self::MaybeInterned) -> Self {
        (maybe_interned.interned(tcx), span)
    }

    fn into_maybe_interned(self) -> Self::MaybeInterned {
        (ty::MaybeInternedClause::Interned(self.0), self.1)
    }

    fn maybe_interned_predicate(
        maybe_interned: &Self::MaybeInterned,
    ) -> MaybeInternedPredicate<'tcx> {
        maybe_interned.0.as_predicate()
    }
}
