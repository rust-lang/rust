//! Definition of `InferCtxtLike` from the librarified type layer.
use std::range::RangeInclusive;

use rustc_data_structures::sso::SsoHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::traits::ObligationCause;
use rustc_middle::ty::relate::RelateResult;
use rustc_middle::ty::relate::combine::PredicateEmittingRelation;
use rustc_middle::ty::{self, Ty, TyCtxt, TypeFoldable};
use rustc_span::{DUMMY_SP, ErrorGuaranteed, Span};
use rustc_type_ir::solve::TyOrConstInferVar;
use rustc_type_ir::{TypeSuperFoldable, TypeVisitableExt};

use super::type_variable::TypeVariableValue;
use super::{
    BoundRegionConversionTime, ConstVariableValue, InferCtxt, OpaqueTypeStorageEntries,
    RegionVariableOrigin, SubregionOrigin,
};

impl<'tcx> rustc_type_ir::InferCtxtLike for InferCtxt<'tcx> {
    type Interner = TyCtxt<'tcx>;

    fn cx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }

    fn next_trait_solver(&self) -> bool {
        self.next_trait_solver
    }

    fn enable_next_solver_overflow_fcw(&self) -> bool {
        self.enable_next_solver_overflow_fcw.get()
    }

    fn disable_trait_solver_fast_paths(&self) -> bool {
        self.disable_trait_solver_fast_paths()
    }

    fn typing_mode_raw(&self) -> ty::TypingMode<'tcx> {
        self.typing_mode_raw()
    }

    fn universe(&self) -> ty::UniverseIndex {
        self.universe()
    }

    fn create_next_universe(&self) -> ty::UniverseIndex {
        self.create_next_universe()
    }
    fn insert_placeholder_assumptions(
        &self,
        u: ty::UniverseIndex,
        assumptions: rustc_type_ir::region_constraint::Assumptions<TyCtxt<'tcx>>,
    ) {
        self.insert_placeholder_assumptions(u, assumptions);
    }

    fn get_placeholder_assumptions(
        &self,
        u: ty::UniverseIndex,
    ) -> rustc_type_ir::region_constraint::Assumptions<TyCtxt<'tcx>> {
        self.get_placeholder_assumptions(u)
    }

    fn get_solver_region_constraint(
        &self,
    ) -> rustc_type_ir::region_constraint::RegionConstraint<TyCtxt<'tcx>> {
        self.get_solver_region_constraint().without_spans()
    }

    fn has_placeholder_assumptions(&self, range: RangeInclusive<ty::UniverseIndex>) -> bool {
        self.has_placeholder_assumptions(range)
    }

    fn overwrite_solver_region_constraint(
        &self,
        constraint: rustc_type_ir::region_constraint::RegionConstraint<TyCtxt<'tcx>>,
        span: Span,
    ) {
        self.overwrite_solver_region_constraint(constraint.with_spans(span));
    }

    fn universe_of_ty(&self, vid: ty::TyVid) -> Option<ty::UniverseIndex> {
        match self.try_resolve_ty_var(vid) {
            Err(universe) => Some(universe),
            Ok(_) => None,
        }
    }

    fn universe_of_region(&self, lt: ty::RegionVid) -> Option<ty::UniverseIndex> {
        match self.inner.borrow_mut().unwrap_region_constraints().try_resolve_region_var(lt) {
            Err(universe) => Some(universe),
            Ok(_) => None,
        }
    }

    fn universe_of_const(&self, ct: ty::ConstVid) -> Option<ty::UniverseIndex> {
        match self.try_resolve_const_var(ct) {
            Err(universe) => Some(universe),
            Ok(_) => None,
        }
    }

    fn root_ty_var(&self, var: ty::TyVid) -> ty::TyVid {
        self.root_var(var)
    }

    fn sub_unification_table_root_var(&self, var: ty::TyVid) -> ty::TyVid {
        self.sub_unification_table_root_var(var)
    }

    #[inline]
    fn is_sub_unification_table_root_var(&self, vid: ty::TyVid) -> bool {
        self.inner
            .borrow()
            .type_variable_storage
            .sub_unification_table_ref()
            .try_probe_value(vid)
            .is_some()
    }

    fn root_const_var(&self, var: ty::ConstVid) -> ty::ConstVid {
        self.root_const_var(var)
    }

    fn shallow_resolve_ty_var(&self, vid: ty::TyVid) -> Ty<'tcx> {
        self.shallow_resolve_ty_var(vid)
    }

    fn shallow_resolve_int_var(&self, vid: ty::IntVid) -> Ty<'tcx> {
        self.shallow_resolve_int_var(vid)
    }

    fn shallow_resolve_float_var(&self, vid: ty::FloatVid) -> Ty<'tcx> {
        self.shallow_resolve_float_var(vid)
    }

    fn shallow_resolve_const_var(&self, vid: ty::ConstVid) -> ty::Const<'tcx> {
        self.shallow_resolve_const_var(vid)
    }

    fn shallow_resolve_region_var(&self, vid: ty::RegionVid) -> ty::Region<'tcx> {
        self.inner
            .borrow_mut()
            .unwrap_region_constraints()
            .shallow_resolve_region_var(self.tcx, vid)
    }

    fn ty_or_const_infer_var_changed(&self, var: TyOrConstInferVar) -> bool {
        self.ty_or_const_infer_var_changed(var)
    }

    fn next_region_infer(&self) -> ty::Region<'tcx> {
        self.next_region_var(RegionVariableOrigin::Misc(DUMMY_SP))
    }

    fn next_ty_infer(&self) -> Ty<'tcx> {
        self.next_ty_var(DUMMY_SP)
    }

    fn next_const_infer(&self) -> ty::Const<'tcx> {
        self.next_const_var(DUMMY_SP)
    }

    fn fresh_args_for_item(&self, def_id: DefId) -> ty::GenericArgs<'tcx> {
        self.fresh_args_for_item(DUMMY_SP, def_id)
    }

    fn instantiate_binder_with_infer<T: TypeFoldable<TyCtxt<'tcx>> + Copy>(
        &self,
        value: ty::Binder<'tcx, T>,
    ) -> T {
        self.instantiate_binder_with_fresh_vars(
            DUMMY_SP,
            BoundRegionConversionTime::HigherRankedType,
            value,
        )
    }

    fn enter_forall_without_assumptions<T: TypeFoldable<TyCtxt<'tcx>>, U>(
        &self,
        value: ty::Binder<'tcx, T>,
        f: impl FnOnce(T) -> U,
    ) -> U {
        self.enter_forall(value, f)
    }

    fn enter_forall_with_empty_assumptions<T: TypeFoldable<TyCtxt<'tcx>>, U>(
        &self,
        value: ty::Binder<'tcx, T>,
        f: impl FnOnce(T) -> U,
    ) -> U {
        let prev_u = self.universe();
        self.enter_forall(value, |value| {
            let u = self.universe();
            if u != prev_u && self.tcx.assumptions_on_binders_any() {
                self.placeholder_assumptions_for_next_solver
                    .borrow_mut()
                    .insert(u, rustc_type_ir::region_constraint::Assumptions::empty());
            }
            f(value)
        })
    }

    fn equate_ty_vids_raw(&self, a: ty::TyVid, b: ty::TyVid) {
        self.inner.borrow_mut().type_variables().equate(a, b);
    }

    fn sub_unify_ty_vids_raw(&self, a: ty::TyVid, b: ty::TyVid) {
        self.sub_unify_ty_vids_raw(a, b);
    }

    fn equate_int_vids_raw(&self, a: ty::IntVid, b: ty::IntVid) {
        self.inner.borrow_mut().int_unification_table().union(a, b);
    }

    fn equate_float_vids_raw(&self, a: ty::FloatVid, b: ty::FloatVid) {
        self.inner.borrow_mut().float_unification_table().union(a, b);
    }

    fn equate_const_vids_raw(&self, a: ty::ConstVid, b: ty::ConstVid) {
        self.inner.borrow_mut().const_unification_table().union(a, b);
    }

    fn instantiate_ty_var_raw(&self, vid: ty::TyVid, ty: Ty<'tcx>) {
        let ty = lower_universe(self, self.try_resolve_ty_var(vid).unwrap_err(), ty);

        self.inner.borrow_mut().type_variables().instantiate(vid, ty);
    }

    fn instantiate_const_var_raw(&self, vid: ty::ConstVid, ct: ty::Const<'tcx>) {
        let ct = lower_universe(self, self.try_resolve_const_var(vid).unwrap_err(), ct);

        self.inner
            .borrow_mut()
            .const_unification_table()
            .union_value(vid, ConstVariableValue::Known { value: ct });
    }

    fn instantiate_ty_var<R: PredicateEmittingRelation<Self>>(
        &self,
        relation: &mut R,
        target_is_expected: bool,
        target_vid: ty::TyVid,
        instantiation_variance: ty::Variance,
        source_ty: Ty<'tcx>,
    ) -> RelateResult<'tcx, ()> {
        self.instantiate_ty_var(
            relation,
            target_is_expected,
            target_vid,
            instantiation_variance,
            source_ty,
        )
    }

    fn instantiate_int_var_raw(&self, vid: ty::IntVid, value: ty::IntVarValue) {
        self.inner.borrow_mut().int_unification_table().union_value(vid, value);
    }

    fn instantiate_float_var_raw(&self, vid: ty::FloatVid, value: ty::FloatVarValue) {
        self.inner.borrow_mut().float_unification_table().union_value(vid, value);
    }

    fn instantiate_const_var<R: PredicateEmittingRelation<Self>>(
        &self,
        relation: &mut R,
        target_is_expected: bool,
        target_vid: ty::ConstVid,
        source_ct: ty::Const<'tcx>,
    ) -> RelateResult<'tcx, ()> {
        self.instantiate_const_var(relation, target_is_expected, target_vid, source_ct)
    }

    fn set_tainted_by_errors(&self, e: ErrorGuaranteed) {
        self.set_tainted_by_errors(e)
    }

    fn shallow_resolve(&self, ty: Ty<'tcx>) -> Ty<'tcx> {
        self.shallow_resolve(ty)
    }
    fn shallow_resolve_const(&self, ct: ty::Const<'tcx>) -> ty::Const<'tcx> {
        self.shallow_resolve_const(ct)
    }

    fn deeply_resolve_ignoring_regions<T>(&self, value: T) -> T
    where
        T: TypeFoldable<TyCtxt<'tcx>>,
    {
        self.deeply_resolve_ignoring_regions(value)
    }

    fn probe<T>(&self, probe: impl FnOnce() -> T) -> T {
        self.probe(|_| probe())
    }

    fn commit_if_ok<T, E>(&self, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        self.commit_if_ok(|_| f())
    }

    fn sub_regions(
        &self,
        sub: ty::Region<'tcx>,
        sup: ty::Region<'tcx>,
        vis: ty::VisibleForLeakCheck,
        span: Span,
    ) {
        self.inner.borrow_mut().unwrap_region_constraints().make_subregion(
            SubregionOrigin::RelateRegionParamBound(span, None),
            sub,
            sup,
            vis,
        );
    }

    fn equate_regions(
        &self,
        a: ty::Region<'tcx>,
        b: ty::Region<'tcx>,
        vis: ty::VisibleForLeakCheck,
        span: Span,
    ) {
        self.inner.borrow_mut().unwrap_region_constraints().make_eqregion(
            SubregionOrigin::RelateRegionParamBound(span, None),
            a,
            b,
            vis,
        );
    }

    fn register_solver_region_constraint(
        &self,
        c: rustc_type_ir::region_constraint::RegionConstraint<TyCtxt<'tcx>>,
        vis: ty::VisibleForLeakCheck,
        span: Span,
    ) {
        self.register_solver_region_constraint(c.with_spans(span), vis);
    }

    fn register_ty_outlives(&self, ty: Ty<'tcx>, r: ty::Region<'tcx>, span: Span) {
        self.register_solver_type_outlives(ty, r, span);
    }

    fn register_deferred_region_outlives(
        &self,
        sup: ty::Region<'tcx>,
        sub: ty::Region<'tcx>,
        span: Span,
    ) {
        use rustc_type_ir::TypeVisitableExt as _;

        let cause = ObligationCause::dummy_with_span(span);

        if self.tcx.assumptions_on_binders_any()
            || self.tcx.sess.opts.unstable_opts.higher_ranked_assumptions
            || sup.has_escaping_bound_vars()
            || sub.has_escaping_bound_vars()
        {
            let witness = Ty::new_imm_ref(self.tcx, sup, self.tcx.types.unit);
            self.register_type_outlives_constraint(witness, sub, &cause);
            return;
        }

        if sup != sub {
            self.register_deferred_region_outlives_constraint(sup, sub, &cause);
        }
    }

    type OpaqueTypeStorageEntries = OpaqueTypeStorageEntries;
    #[inline]
    fn opaque_types_storage_num_entries(&self) -> OpaqueTypeStorageEntries {
        self.inner.borrow_mut().opaque_types().num_entries()
    }
    fn clone_opaque_types_lookup_table(&self) -> Vec<(ty::OpaqueTypeKey<'tcx>, Ty<'tcx>)> {
        self.inner.borrow_mut().opaque_types().iter_lookup_table().map(|(k, h)| (k, h.ty)).collect()
    }
    fn clone_duplicate_opaque_types(&self) -> Vec<(ty::OpaqueTypeKey<'tcx>, Ty<'tcx>)> {
        self.inner
            .borrow_mut()
            .opaque_types()
            .iter_duplicate_entries()
            .map(|(k, h)| (k, h.ty))
            .collect()
    }
    fn clone_opaque_types_added_since(
        &self,
        prev_entries: OpaqueTypeStorageEntries,
    ) -> Vec<(ty::OpaqueTypeKey<'tcx>, Ty<'tcx>)> {
        self.inner
            .borrow_mut()
            .opaque_types()
            .opaque_types_added_since(prev_entries)
            .map(|(k, h)| (k, h.ty))
            .collect()
    }
    fn opaques_with_sub_unified_hidden_type(&self, ty: ty::TyVid) -> Vec<ty::OpaqueAliasTy<'tcx>> {
        self.opaques_with_sub_unified_hidden_type(ty)
    }

    fn register_hidden_type_in_storage(
        &self,
        opaque_type_key: ty::OpaqueTypeKey<'tcx>,
        hidden_ty: Ty<'tcx>,
        span: Span,
    ) -> Option<Ty<'tcx>> {
        self.register_hidden_type_in_storage(
            opaque_type_key,
            ty::ProvisionalHiddenType { span, ty: hidden_ty },
        )
    }
    fn add_duplicate_opaque_type(
        &self,
        opaque_type_key: ty::OpaqueTypeKey<'tcx>,
        hidden_ty: Ty<'tcx>,
        span: Span,
    ) {
        self.inner
            .borrow_mut()
            .opaque_types()
            .add_duplicate(opaque_type_key, ty::ProvisionalHiddenType { span, ty: hidden_ty })
    }

    fn reset_opaque_types(&self) {
        let _ = self.take_opaque_types();
    }
}

fn lower_universe<'tcx, T: TypeFoldable<TyCtxt<'tcx>> + Copy>(
    infcx: &InferCtxt<'tcx>,
    for_universe: ty::UniverseIndex,
    value: T,
) -> T {
    let value = value.fold_with(&mut LowerUniverseFolder {
        infcx,
        for_universe,
        cache: Default::default(),
    });

    // This assertion is needed because we don't lower the universes of placeholders
    // in the folder.
    #[cfg(debug_assertions)]
    {
        let value_universe = ty::max_universe(infcx, value);
        assert!(
            for_universe.can_name(value_universe),
            "variable in universe {:?} can't name value in universe {:?}",
            for_universe,
            value_universe,
        );
    }

    value
}

/// Canonicalizing inputs puts all inference variables and placeholders
/// into the root universe.
///
/// This means when instantiating the query response we need to pull
/// down the universe of returned `var_values` to the universe of
/// the inference variable in `orig_values`.
///
/// This folder is similar to the `Generalizer`, except that it simply
/// structurally folds non-rigid aliases as these should have already
/// been generalized in the query so we shouldn't try to do it again.
struct LowerUniverseFolder<'a, 'tcx> {
    infcx: &'a InferCtxt<'tcx>,
    for_universe: ty::UniverseIndex,
    cache: SsoHashMap<Ty<'tcx>, Ty<'tcx>>,
}
impl<'a, 'tcx> ty::TypeFolder<TyCtxt<'tcx>> for LowerUniverseFolder<'a, 'tcx> {
    fn cx(&self) -> TyCtxt<'tcx> {
        self.infcx.tcx
    }

    fn fold_ty(&mut self, t: Ty<'tcx>) -> Ty<'tcx> {
        if !(t.has_free_regions() || t.has_infer()) {
            return t;
        }

        if let Some(&answer) = self.cache.get(&t) {
            return answer;
        }

        let folded = match t.kind() {
            ty::Infer(ty::TyVar(vid)) => {
                let vid = self.infcx.root_var(vid);
                let probe = self.infcx.inner.borrow_mut().type_variables().probe(vid);
                match probe {
                    TypeVariableValue::Known { value: u } => u.super_fold_with(self),
                    TypeVariableValue::Unknown { universe } => {
                        if self.for_universe.can_name(universe) {
                            t
                        } else {
                            let mut inner = self.infcx.inner.borrow_mut();
                            let origin = inner.type_variables().var_origin(vid);
                            let new_var_id =
                                inner.type_variables().new_var(self.for_universe, origin);
                            inner.type_variables().equate(vid, new_var_id);
                            Ty::new_var(self.cx(), new_var_id)
                        }
                    }
                }
            }
            _ => t.super_fold_with(self),
        };

        self.cache.insert(t, folded);
        folded
    }

    fn fold_const(&mut self, c: ty::Const<'tcx>) -> ty::Const<'tcx> {
        if !(c.has_free_regions() || c.has_infer()) {
            return c;
        }

        match c.kind() {
            ty::ConstKind::Infer(ty::InferConst::Var(vid)) => {
                let vid = self.infcx.root_const_var(vid);
                let universe = match self.infcx.try_resolve_const_var(vid) {
                    Ok(value) => return value.fold_with(self),
                    Err(universe) => universe,
                };
                if self.for_universe.can_name(universe) {
                    c
                } else {
                    let origin = self.infcx.const_var_origin(vid).unwrap();
                    let new_var_id = self
                        .infcx
                        .inner
                        .borrow_mut()
                        .const_unification_table()
                        .new_key(ConstVariableValue::Unknown {
                            origin,
                            universe: self.for_universe,
                        })
                        .vid;

                    self.infcx.inner.borrow_mut().const_unification_table().union(vid, new_var_id);

                    ty::Const::new_var(self.cx(), new_var_id)
                }
            }
            _ => c.super_fold_with(self),
        }
    }

    fn fold_region(&mut self, r: ty::Region<'tcx>) -> ty::Region<'tcx> {
        match r.kind() {
            ty::ReBound(..) | ty::ReErased => r,
            _ => {
                let r_universe = self.infcx.universe_of_region(r);
                if self.for_universe.can_name(r_universe) {
                    r
                } else {
                    // FIXME: unfortunately we lose the relating span here unless we take another
                    // argument.
                    let new_region = self.infcx.next_region_var_in_universe(
                        RegionVariableOrigin::Misc(DUMMY_SP),
                        self.for_universe,
                    );
                    self.infcx.equate_regions(
                        SubregionOrigin::RelateRegionParamBound(DUMMY_SP, None),
                        r,
                        new_region,
                        ty::VisibleForLeakCheck::Yes,
                    );
                    new_region
                }
            }
        }
    }
}

impl<'tcx> InferCtxt<'tcx> {
    pub fn register_solver_type_outlives(&self, ty: Ty<'tcx>, r: ty::Region<'tcx>, span: Span) {
        use rustc_type_ir::TypeVisitableExt as _;
        use rustc_type_ir::outlives::{Component, push_outlives_components};

        let cause = ObligationCause::dummy_with_span(span);

        let resolved = self.deeply_resolve_ignoring_regions(ty);

        // Assumptions-on-binders uses a different constraint representation.
        if self.tcx.assumptions_on_binders_any()
            || self.tcx.sess.opts.unstable_opts.higher_ranked_assumptions
            || resolved.has_non_region_infer()
            || resolved.has_non_rigid_aliases()
            || resolved.has_escaping_bound_vars()
            || r.has_escaping_bound_vars()
        {
            self.register_type_outlives_constraint(ty, r, &cause);
            return;
        }

        if resolved.is_global() {
            return;
        }

        enum Atom<'tcx> {
            Region(ty::Region<'tcx>),
            Type(Ty<'tcx>),
        }

        // Don't register constraints until decomposition succeeds.
        fn collect<'tcx>(
            tcx: TyCtxt<'tcx>,
            components: &[Component<TyCtxt<'tcx>>],
            atoms: &mut Vec<Atom<'tcx>>,
        ) -> bool {
            for component in components {
                match component {
                    Component::Region(region) => {
                        atoms.push(Atom::Region(*region));
                    }
                    Component::Param(param) => {
                        atoms.push(Atom::Type(Ty::new_param(tcx, param.index, param.name)));
                    }
                    Component::Placeholder(placeholder) => {
                        atoms.push(Atom::Type(Ty::new_placeholder(tcx, *placeholder)));
                    }
                    Component::Alias(is_rigid, alias) => {
                        atoms.push(Atom::Type(Ty::new_alias(tcx, *is_rigid, *alias)));
                    }
                    Component::EscapingAlias(_) => {
                        // Leave escaping aliases to the existing outlives checker.
                        return false;
                    }
                    Component::UnresolvedInferenceVariable(_) => {
                        return false;
                    }
                }
            }

            true
        }

        let mut components = Default::default();
        push_outlives_components(self.tcx, resolved, &mut components);

        let mut atoms = Vec::new();

        if !collect(self.tcx, &components, &mut atoms) {
            self.register_type_outlives_constraint(ty, r, &cause);
            return;
        }

        for atom in atoms {
            match atom {
                Atom::Region(region) if region == r => {}

                Atom::Region(region) => {
                    self.register_deferred_region_outlives_constraint(region, r, &cause);
                }

                Atom::Type(component) => {
                    if !component.is_global() {
                        self.register_type_outlives_constraint_inner(
                            super::TypeOutlivesConstraint {
                                sup: component.into(),
                                sub_region: r,
                                origin: SubregionOrigin::RelateParamBound(span, ty, None),
                            },
                        );
                    }
                }
            }
        }
    }
}
