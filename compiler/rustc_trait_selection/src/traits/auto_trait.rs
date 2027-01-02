//! Support code for rustdoc and external tools.
//! You really don't want to be using this unless you need to.

use std::collections::VecDeque;
use std::iter;

use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexMap, FxIndexSet, IndexEntry};
use rustc_data_structures::unord::UnordSet;
use rustc_hir::def_id::CRATE_DEF_ID;
use rustc_infer::infer::{DefineOpaqueTypes, RegionVariableOrigin};
use rustc_middle::ty::{Region, RegionVid};
use rustc_span::DUMMY_SP;
use tracing::debug;

use super::*;
use crate::diagnostics::UnableToConstructConstantValue;
use crate::infer::TypeFreshener;
use crate::infer::region_constraints::{ConstraintKind, LegacyRegionConstraintData};
use crate::regions::OutlivesEnvironmentBuildExt;
use crate::traits::project::ProjectAndUnifyResult;

// FIXME(twk): this is obviously not nice to duplicate like that
#[derive(Eq, PartialEq, Hash, Copy, Clone, Debug)]
pub enum RegionTarget<'tcx> {
    Region(Region<'tcx>),
    RegionVid(RegionVid),
}

#[derive(Default, Debug, Clone)]
pub struct RegionDeps<'tcx> {
    pub larger: FxIndexSet<RegionTarget<'tcx>>,
    pub smaller: FxIndexSet<RegionTarget<'tcx>>,
}

pub enum AutoTraitResult<A> {
    NoImpl,
    ExplicitImpl,
    PositiveImpl(A),
    NegativeImpl,
}

pub struct AutoTraitInfo<'cx> {
    pub full_user_env: ty::ParamEnv<'cx>,
    pub region_data: LegacyRegionConstraintData<'cx>,
    pub vid_to_region: FxIndexMap<ty::RegionVid, ty::Region<'cx>>,
}

pub struct AutoTraitFinder<'tcx> {
    tcx: TyCtxt<'tcx>,
}

impl<'tcx> AutoTraitFinder<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        AutoTraitFinder { tcx }
    }

    /// Makes a best effort to determine whether and under which conditions an auto trait is
    /// implemented for a type. For example, if you have
    ///
    /// ```
    /// struct Foo<T> { data: Box<T> }
    /// ```
    ///
    /// then this might return that `Foo<T>: Send` if `T: Send` (encoded in the AutoTraitResult
    /// type). The analysis attempts to account for custom impls as well as other complex cases.
    /// This result is intended for use by rustdoc and other such consumers.
    ///
    /// (Note that due to the coinductive nature of Send, the full and correct result is actually
    /// quite simple to generate. That is, when a type has no custom impl, it is Send iff its field
    /// types are all Send. So, in our example, we might have that `Foo<T>: Send` if `Box<T>: Send`.
    /// But this is often not the best way to present to the user.)
    ///
    /// Warning: The API should be considered highly unstable, and it may be refactored or removed
    /// in the future.
    pub fn find_auto_trait_generics<A>(
        &self,
        ty: Ty<'tcx>,
        typing_env: ty::TypingEnv<'tcx>,
        trait_did: DefId,
        mut auto_trait_callback: impl FnMut(AutoTraitInfo<'tcx>) -> A,
    ) -> AutoTraitResult<A> {
        let tcx = self.tcx;

        // Without `#![feature(forget_trait)]`, assume absolutely all types are forget.
        // Without `#![feature(move_trait)]`, assume absolutely all types are move.
        if !tcx.features().forget_trait() && tcx.is_forget_trait(trait_did)
            || !tcx.features().move_trait() && tcx.is_move_trait(trait_did)
        {
            let info = AutoTraitInfo {
                full_user_env: typing_env.param_env,
                region_data: Default::default(),
                vid_to_region: Default::default(),
            };
            return AutoTraitResult::PositiveImpl(auto_trait_callback(info));
        }

        if tcx.next_trait_solver_globally() {
            return self.find_auto_trait_generics_next_solver(
                ty,
                typing_env,
                trait_did,
                auto_trait_callback,
            );
        }

        let trait_ref = ty::TraitRef::new(tcx, trait_did, [ty]);

        let (infcx, orig_env) = tcx.infer_ctxt().build_with_typing_env(typing_env);
        let mut selcx = SelectionContext::new(&infcx);
        for polarity in [ty::ClausePolarity::Positive, ty::ClausePolarity::Negative] {
            let result = selcx.select(&Obligation::new(
                tcx,
                ObligationCause::dummy(),
                orig_env,
                ty::TraitClause { trait_ref, polarity },
            ));
            if let Ok(Some(ImplSource::UserDefined(_))) = result {
                debug!("find_auto_trait_generics({trait_ref:?}): manual impl found, bailing out");
                // If an explicit impl exists, it always takes priority over an auto impl
                return AutoTraitResult::ExplicitImpl;
            }
        }

        let (infcx, orig_env) = tcx.infer_ctxt().build_with_typing_env(typing_env);
        let mut fresh_preds = FxIndexSet::default();

        // Due to the way projections are handled by SelectionContext, we need to run
        // evaluate_predicates twice: once on the original param env, and once on the result of
        // the first evaluate_predicates call.
        //
        // The problem is this: most of rustc, including SelectionContext and traits::project,
        // are designed to work with a concrete usage of a type (e.g., Vec<u8>
        // fn<T>() { Vec<T> }. This information will generally never change - given
        // the 'T' in fn<T>() { ... }, we'll never know anything else about 'T'.
        // If we're unable to prove that 'T' implements a particular trait, we're done -
        // there's nothing left to do but error out.
        //
        // However, synthesizing an auto trait impl works differently. Here, we start out with
        // a set of initial conditions - the ParamEnv of the struct/enum/union we're dealing
        // with - and progressively discover the conditions we need to fulfill for it to
        // implement a certain auto trait. This ends up breaking two assumptions made by trait
        // selection and projection:
        //
        // * We can always cache the result of a particular trait selection for the lifetime of
        // an InfCtxt
        // * Given a projection bound such as '<T as SomeTrait>::SomeItem = K', if 'T:
        // SomeTrait' doesn't hold, then we don't need to care about the 'SomeItem = K'
        //
        // We fix the first assumption by manually clearing out all of the InferCtxt's caches
        // in between calls to SelectionContext.select. This allows us to keep all of the
        // intermediate types we create bound to the 'tcx lifetime, rather than needing to lift
        // them between calls.
        //
        // We fix the second assumption by reprocessing the result of our first call to
        // evaluate_predicates. Using the example of '<T as SomeTrait>::SomeItem = K', our first
        // pass will pick up 'T: SomeTrait', but not 'SomeItem = K'. On our second pass,
        // traits::project will see that 'T: SomeTrait' is in our ParamEnv, allowing
        // SelectionContext to return it back to us.

        let Some((new_env, user_env)) =
            self.evaluate_predicates(&infcx, trait_did, ty, orig_env, orig_env, &mut fresh_preds)
        else {
            return AutoTraitResult::NegativeImpl;
        };

        let (full_env, full_user_env) = self
            .evaluate_predicates(&infcx, trait_did, ty, new_env, user_env, &mut fresh_preds)
            .unwrap_or_else(|| {
                panic!("Failed to fully process: {ty:?} {trait_did:?} {orig_env:?}")
            });

        debug!(
            "find_auto_trait_generics({:?}): fulfilling \
             with {:?}",
            trait_ref, full_env
        );

        // At this point, we already have all of the bounds we need. FulfillmentContext is used
        // to store all of the necessary region/lifetime bounds in the InferContext, as well as
        // an additional sanity check.
        let ocx = ObligationCtxt::new(&infcx);
        ocx.register_bound(ObligationCause::dummy(), full_env, ty, trait_did);
        let errors = ocx.evaluate_obligations_error_on_ambiguity();
        if !errors.no_errors() {
            panic!("Unable to fulfill trait {trait_did:?} for '{ty:?}': {errors:?}");
        }

        let outlives_env = OutlivesEnvironment::new(&infcx, CRATE_DEF_ID, full_env, []);
        let _ = infcx.process_registered_type_outlives_constraints(&outlives_env);

        // We don't use the new style constraints with the old solver.
        let region_data =
            infcx.inner.borrow_mut().unwrap_region_constraints().legacy_data().clone();

        let vid_to_region = self.map_vid_to_region(&region_data);

        let info = AutoTraitInfo { full_user_env, region_data, vid_to_region };

        AutoTraitResult::PositiveImpl(auto_trait_callback(info))
    }

    fn find_auto_trait_generics_next_solver<A>(
        &self,
        ty: Ty<'tcx>,
        typing_env: ty::TypingEnv<'tcx>,
        trait_did: DefId,
        mut auto_trait_callback: impl FnMut(AutoTraitInfo<'tcx>) -> A,
    ) -> AutoTraitResult<A> {
        // When the new solver is enabled globally we keep things deliberately
        // simple. The precise auto-trait synthesis depends on old-solver
        // internals, so here we only synthesize a simple field-based auto-trait
        // impl for ADTs, primitives and some simple types such as tuples.
        //
        // If the self type is none of those we return `NoImpl` instead of trying
        // to do anything fancy. To decide whether to emit a negative impl, we
        // replace the ty's generic arguments with inference variables and
        // check whether the auto trait can hold. A true error from that probe
        // becomes a `NegativeImpl`, otherwise we continue on to emit the
        // imprecise field-based impl.
        //
        // This keeps rustdoc from ICE-ing while `-Znext-solver=globally` is
        // used for testing, even if the generated synthetic impls are less
        // precise.
        match ty.kind() {
            // Uninteresting or shouldn't be encountered types.
            // Perhaps we'd like to assert on the later, but since this is
            // a makeshift hack so let's not break things.
            ty::Foreign(_)
            | ty::FnDef(_, _)
            | ty::UnsafeBinder(_)
            | ty::Dynamic(_, _)
            | ty::Closure(_, _)
            | ty::CoroutineClosure(_, _)
            | ty::Coroutine(_, _)
            | ty::CoroutineWitness(_, _)
            | ty::Bound(_, _)
            | ty::Placeholder(_)
            | ty::Infer(_)
            | ty::Error(_)
            | ty::Param(_) => {
                return AutoTraitResult::NoImpl;
            }

            ty::Bool
            | ty::Char
            | ty::Int(_)
            | ty::Uint(_)
            | ty::Float(_)
            | ty::Adt(_, _)
            | ty::Str
            | ty::Array(_, _)
            | ty::Pat(_, _)
            | ty::Slice(_)
            | ty::RawPtr(_, _)
            | ty::Ref(_, _, _)
            | ty::FnPtr(_, _)
            | ty::Never
            | ty::Tuple(_)
            | ty::Alias(_, _) => {}

            ty::View(..) => unimplemented!("FIXME: View type"),
        }

        let tcx = self.tcx;

        let mut disqualifying_impl = None;
        tcx.for_each_impl_reject_via_simplified_self_ty(trait_did, ty, |impl_def_id| {
            disqualifying_impl = Some(impl_def_id);
        });
        if let Some(impl_def_id) = disqualifying_impl {
            debug!(
                "find_auto_trait_generics({:?}): possible manual impl {impl_def_id:?} found, bailing",
                ty::TraitRef::new(tcx, trait_did, [ty]),
            );
            return AutoTraitResult::ExplicitImpl;
        }

        let (infcx, orig_env) = tcx.infer_ctxt().build_with_typing_env(typing_env);
        let fresh_ty = if !ty.has_param() {
            ty
        } else {
            // We manually instantiate the generic args with inference variables
            // here to also trivially handle builtin types.
            let mut tys = FxHashMap::default();
            let mut regions = FxHashMap::default();
            let mut consts = FxHashMap::default();
            ty.fold_with(&mut ty::BottomUpFolder {
                tcx,
                ty_op: |ty| {
                    let ty::Param(_) = ty.kind() else {
                        return ty;
                    };
                    *tys.entry(ty).or_insert_with(|| infcx.next_ty_var(DUMMY_SP))
                },
                lt_op: |lt| {
                    let ty::ReEarlyParam(param) = lt.kind() else {
                        return lt;
                    };
                    *regions.entry(lt).or_insert_with(|| {
                        infcx.next_region_var(RegionVariableOrigin::RegionParameterDefinition(
                            DUMMY_SP, param.name,
                        ))
                    })
                },
                ct_op: |ct| {
                    let ty::ConstKind::Param(_) = ct.kind() else {
                        return ct;
                    };
                    *consts.entry(ct).or_insert_with(|| infcx.next_const_var(DUMMY_SP))
                },
            })
        };
        let ocx = ObligationCtxt::new(&infcx);
        ocx.register_bound(ObligationCause::dummy(), orig_env, fresh_ty, trait_did);
        let errors = ocx.try_evaluate_obligations();
        if !errors.no_errors() {
            return AutoTraitResult::NegativeImpl;
        }

        /// Gather types that needs to be the RHS of the where bounds for auto trait impls,
        /// by recursing into each field type. This is a recursive function rather than a
        /// `TypeVisitor` because we have to look into nested fields.
        fn gather_constituent_tys<'tcx>(
            tcx: TyCtxt<'tcx>,
            ty: Ty<'tcx>,
            trait_did: DefId,
            constituents: &mut Vec<Ty<'tcx>>,
            visited: &mut FxHashSet<Ty<'tcx>>,
            depth: usize,
        ) {
            if !tcx.recursion_limit().value_within_limit(depth) {
                return;
            }

            if !visited.insert(ty) {
                return;
            }

            let depth = depth + 1;

            // If the type has any explicit impl for the trait, we just add a
            // `where {type}: Trait` bound instead of recursing into its nested fields.
            let mut has_disqualifying_impl = false;
            tcx.for_each_impl_reject_via_simplified_self_ty(trait_did, ty, |_| {
                has_disqualifying_impl = true;
            });
            if has_disqualifying_impl {
                constituents.push(ty);
                return;
            }

            match ty.kind() {
                ty::Param(_) => {
                    constituents.push(ty);
                }

                // Primitive types which don't need to consider generics
                ty::Bool
                | ty::Char
                | ty::Int(_)
                | ty::Uint(_)
                | ty::Float(_)
                | ty::Never
                | ty::Str
                | ty::FnPtr(_, _) => {}

                ty::Adt(adt_def, args) => {
                    // For `PhantomData<T>`, we pass `T`.
                    if adt_def.is_phantom_data() {
                        gather_constituent_tys(
                            tcx,
                            args.type_at(0),
                            trait_did,
                            constituents,
                            visited,
                            depth,
                        );
                        return;
                    }

                    for field_ty in
                        adt_def.all_fields().map(|field| field.ty(tcx, args).skip_norm_wip())
                    {
                        gather_constituent_tys(
                            tcx,
                            field_ty,
                            trait_did,
                            constituents,
                            visited,
                            depth,
                        );
                    }
                }

                ty::RawPtr(elem, _) | ty::Ref(_, elem, _) => {
                    gather_constituent_tys(tcx, elem, trait_did, constituents, visited, depth);
                }

                ty::Array(elem, _) | ty::Pat(elem, _) | ty::Slice(elem) => {
                    gather_constituent_tys(tcx, elem, trait_did, constituents, visited, depth);
                }
                ty::Tuple(tys) => {
                    for elem in tys {
                        gather_constituent_tys(tcx, elem, trait_did, constituents, visited, depth);
                    }
                }

                // Aliases can be mentioned in fields
                ty::Alias(_, _) => {
                    constituents.push(ty);
                }

                ty::Foreign(_)
                | ty::FnDef(_, _)
                | ty::UnsafeBinder(_)
                | ty::Dynamic(_, _)
                | ty::Closure(_, _)
                | ty::CoroutineClosure(_, _)
                | ty::Coroutine(_, _)
                | ty::CoroutineWitness(_, _)
                | ty::Bound(_, _)
                | ty::Placeholder(_)
                | ty::Infer(_)
                | ty::Error(_) => {}

                ty::View(..) => unimplemented!("FIXME: View type"),
            }
        }

        let mut constituent_tys = vec![];
        gather_constituent_tys(
            tcx,
            ty,
            trait_did,
            &mut constituent_tys,
            &mut Default::default(),
            0,
        );

        let full_user_env: Vec<_> = orig_env
            .caller_bounds()
            .all_clauses_interned(tcx)
            .iter()
            .chain(constituent_tys.into_iter().map(|constituent_ty| {
                ty::TraitClause {
                    trait_ref: ty::TraitRef::new(tcx, trait_did, [constituent_ty]),
                    polarity: ty::ClausePolarity::Positive,
                }
                .upcast(tcx)
            }))
            .collect();
        let full_user_env = if full_user_env.has_aliases() {
            // We already have `normalize_param_env_or_error` and this does
            // the similar thing. But we cannot use it because..
            //
            // - `normalize_param_env_or_error` elaborates the clauses but
            //   we don't want to do that here.
            // - Instead of erroring, we'd like to just fallback to
            //   unnormalized clauses.
            //
            // And `normalize_param_env_or_error` normalizes outlives clauses
            // separately to avoid lots of inferred otlives predicates on
            // assoc types causing problems but we don't need to do that because
            // we don't elaborate the clauses to be normalized.
            let elaborated_env: Vec<_> =
                util::elaborate(tcx, full_user_env.iter().copied()).collect();
            let elaborated_env = ty::set_type_aliases_to_rigid(tcx, elaborated_env);
            let elaborated_env =
                ty::ParamEnv::new(tcx, set_projection_term_to_non_rigid(tcx, elaborated_env));
            let infcx = tcx.infer_ctxt().ignoring_regions().build(TypingMode::non_body_analysis());
            let ocx = ObligationCtxt::new(&infcx);
            let normalized = ocx.normalize(
                &ObligationCause::dummy(),
                elaborated_env,
                Unnormalized::new_wip(full_user_env.clone()),
            );

            let errors = ocx.evaluate_obligations_error_on_ambiguity();
            let normalized = infcx.deeply_resolve_ignoring_regions(normalized);

            if errors.has_errors() || normalized.has_infer() { full_user_env } else { normalized }
        } else {
            full_user_env
        };

        let info = AutoTraitInfo {
            full_user_env: ty::ParamEnv::new(tcx, full_user_env),
            region_data: LegacyRegionConstraintData::default(),
            vid_to_region: FxIndexMap::default(),
        };
        AutoTraitResult::PositiveImpl(auto_trait_callback(info))
    }

    /// The core logic responsible for computing the bounds for our synthesized impl.
    ///
    /// To calculate the bounds, we call `SelectionContext.select` in a loop. Like
    /// `FulfillmentContext`, we recursively select the nested obligations of predicates we
    /// encounter. However, whenever we encounter an `UnimplementedError` involving a type
    /// parameter, we add it to our `ParamEnv`. Since our goal is to determine when a particular
    /// type implements an auto trait, Unimplemented errors tell us what conditions need to be met.
    ///
    /// This method ends up working somewhat similarly to `FulfillmentContext`, but with a few key
    /// differences. `FulfillmentContext` works under the assumption that it's dealing with concrete
    /// user code. According, it considers all possible ways that a `Predicate` could be met, which
    /// isn't always what we want for a synthesized impl. For example, given the predicate `T:
    /// Iterator`, `FulfillmentContext` can end up reporting an Unimplemented error for `T:
    /// IntoIterator` -- since there's an implementation of `Iterator` where `T: IntoIterator`,
    /// `FulfillmentContext` will drive `SelectionContext` to consider that impl before giving up.
    /// If we were to rely on `FulfillmentContext`s decision, we might end up synthesizing an impl
    /// like this:
    /// ```ignore (illustrative)
    /// impl<T> Send for Foo<T> where T: IntoIterator
    /// ```
    /// While it might be technically true that Foo implements Send where `T: IntoIterator`,
    /// the bound is overly restrictive - it's really only necessary that `T: Iterator`.
    ///
    /// For this reason, `evaluate_predicates` handles predicates with type variables specially.
    /// When we encounter an `Unimplemented` error for a bound such as `T: Iterator`, we immediately
    /// add it to our `ParamEnv`, and add it to our stack for recursive evaluation. When we later
    /// select it, we'll pick up any nested bounds, without ever inferring that `T: IntoIterator`
    /// needs to hold.
    ///
    /// One additional consideration is supertrait bounds. Normally, a `ParamEnv` is only ever
    /// constructed once for a given type. As part of the construction process, the `ParamEnv` will
    /// have any supertrait bounds normalized -- e.g., if we have a type `struct Foo<T: Copy>`, the
    /// `ParamEnv` will contain `T: Copy` and `T: Clone`, since `Copy: Clone`. When we construct our
    /// own `ParamEnv`, we need to do this ourselves, through `traits::elaborate`, or
    /// else `SelectionContext` will choke on the missing predicates. However, this should never
    /// show up in the final synthesized generics: we don't want our generated docs page to contain
    /// something like `T: Copy + Clone`, as that's redundant. Therefore, we keep track of a
    /// separate `user_env`, which only holds the predicates that will actually be displayed to the
    /// user.
    fn evaluate_predicates(
        &self,
        infcx: &InferCtxt<'tcx>,
        trait_did: DefId,
        ty: Ty<'tcx>,
        param_env: ty::ParamEnv<'tcx>,
        user_env: ty::ParamEnv<'tcx>,
        fresh_preds: &mut FxIndexSet<ty::Predicate<'tcx>>,
    ) -> Option<(ty::ParamEnv<'tcx>, ty::ParamEnv<'tcx>)> {
        let tcx = infcx.tcx;

        // Don't try to process any nested obligations involving predicates
        // that are already in the `ParamEnv` (modulo regions): we already
        // know that they must hold.
        for clause in param_env.caller_bounds().all_clauses_interned(infcx.tcx).iter() {
            fresh_preds.insert(self.clean_pred(infcx, clause.as_predicate()));
        }

        let mut select = SelectionContext::new(infcx);

        let mut already_visited = UnordSet::new();
        let mut predicates = VecDeque::new();
        predicates.push_back(ty::Binder::dummy(ty::TraitClause {
            trait_ref: ty::TraitRef::new(infcx.tcx, trait_did, [ty]),

            // Auto traits are positive
            polarity: ty::ClausePolarity::Positive,
        }));

        let computed_clauses =
            param_env.caller_bounds().all_clauses_interned(infcx.tcx).iter().collect::<Vec<_>>();
        let mut user_computed_clauses: FxIndexSet<_> =
            user_env.caller_bounds().all_clauses_interned(infcx.tcx).iter().collect();
        let mut prev_user_computed_clauses = None::<FxIndexSet<_>>;

        let mut new_env = param_env;
        let dummy_cause = ObligationCause::dummy();

        while let Some(pred) = predicates.pop_front() {
            if !already_visited.insert(pred) {
                continue;
            }

            // Call `infcx.deeply_resolve_ignoring_regions` to see if we can
            // get rid of any inference variables.
            let obligation = infcx.deeply_resolve_ignoring_regions(Obligation::new(
                tcx,
                dummy_cause.clone(),
                new_env,
                pred,
            ));
            let result = select.poly_select(&obligation);

            match result {
                Ok(Some(ref impl_source)) => {
                    // If we see an explicit negative impl (e.g., `impl !Send for MyStruct`),
                    // we immediately bail out, since it's impossible for us to continue.

                    if let ImplSource::UserDefined(ImplSourceUserDefinedData {
                        impl_def_id, ..
                    }) = impl_source
                    {
                        // Blame 'tidy' for the weird bracket placement.
                        if infcx.tcx.impl_polarity(*impl_def_id) != ty::ImplPolarity::Positive {
                            debug!(
                                "evaluate_nested_obligations: found explicit negative impl\
                                        {:?}, bailing out",
                                impl_def_id
                            );
                            return None;
                        }
                    }

                    let obligations = impl_source.borrow_nested_obligations().iter().cloned();

                    if !self.evaluate_nested_obligations(
                        ty,
                        obligations,
                        &mut user_computed_clauses,
                        fresh_preds,
                        &mut predicates,
                        &mut select,
                    ) {
                        return None;
                    }
                }
                Ok(None) => {}
                Err(SelectionError::Unimplemented) => {
                    if self.is_param_no_infer(pred.skip_binder().trait_ref.args) {
                        already_visited.remove(&pred);
                        self.add_user_clause(&mut user_computed_clauses, pred.upcast(self.tcx));
                        predicates.push_back(pred);
                    } else {
                        debug!(
                            "evaluate_nested_obligations: `Unimplemented` found, bailing: \
                             {:?} {:?} {:?}",
                            ty,
                            pred,
                            pred.skip_binder().trait_ref.args
                        );
                        return None;
                    }
                }
                _ => panic!("Unexpected error for '{ty:?}': {result:?}"),
            };

            // `computed_clauses` doesn't change, only `user_computed_clauses` does.
            // except not always! If it didn't, we can stop here.
            if prev_user_computed_clauses
                .as_ref()
                .is_some_and(|prev| prev == &user_computed_clauses)
            {
                continue;
            }
            prev_user_computed_clauses = Some(user_computed_clauses.clone());

            let normalized_preds = elaborate(
                tcx,
                computed_clauses.iter().copied().chain(user_computed_clauses.iter().cloned()),
            );
            new_env = ty::ParamEnv::new(tcx, normalized_preds);
        }

        let final_user_env = ty::ParamEnv::new(tcx, user_computed_clauses.into_iter());
        debug!(
            "evaluate_nested_obligations(ty={:?}, trait_did={:?}): succeeded with '{:?}' \
             '{:?}'",
            ty, trait_did, new_env, final_user_env
        );

        Some((new_env, final_user_env))
    }

    /// This method is designed to work around the following issue:
    /// When we compute auto trait bounds, we repeatedly call `SelectionContext.select`,
    /// progressively building a `ParamEnv` based on the results we get.
    /// However, our usage of `SelectionContext` differs from its normal use within the compiler,
    /// in that we capture and re-reprocess predicates from `Unimplemented` errors.
    ///
    /// This can lead to a corner case when dealing with region parameters.
    /// During our selection loop in `evaluate_predicates`, we might end up with
    /// two trait predicates that differ only in their region parameters:
    /// one containing a HRTB lifetime parameter, and one containing a 'normal'
    /// lifetime parameter. For example:
    /// ```ignore (illustrative)
    /// T as MyTrait<'a>
    /// T as MyTrait<'static>
    /// ```
    /// If we put both of these predicates in our computed `ParamEnv`, we'll
    /// confuse `SelectionContext`, since it will (correctly) view both as being applicable.
    ///
    /// To solve this, we pick the 'more strict' lifetime bound -- i.e., the HRTB
    /// Our end goal is to generate a user-visible description of the conditions
    /// under which a type implements an auto trait. A trait predicate involving
    /// a HRTB means that the type needs to work with any choice of lifetime,
    /// not just one specific lifetime (e.g., `'static`).
    fn add_user_clause(
        &self,
        user_computed_clauses: &mut FxIndexSet<ty::Clause<'tcx>>,
        new_clause: ty::Clause<'tcx>,
    ) {
        let mut should_add_new = true;
        user_computed_clauses.retain(|&old_clause| {
            if let (ty::ClauseKind::Trait(new_trait), ty::ClauseKind::Trait(old_trait)) =
                (new_clause.kind().skip_binder(), old_clause.kind().skip_binder())
            {
                if new_trait.def_id() == old_trait.def_id() {
                    let new_args = new_trait.trait_ref.args;
                    let old_args = old_trait.trait_ref.args;

                    if !new_args.terms().eq(old_args.terms()) {
                        // We can't compare lifetimes if the types are different,
                        // so skip checking `old_clause`.
                        return true;
                    }

                    for (new_region, old_region) in
                        iter::zip(new_args.regions(), old_args.regions())
                    {
                        match (new_region.kind(), old_region.kind()) {
                            // If both predicates have an `ReBound` (a HRTB) in the
                            // same spot, we do nothing.
                            (ty::ReBound(_, _), ty::ReBound(_, _)) => {}

                            (ty::ReBound(_, _), _) | (_, ty::ReVar(_)) => {
                                // One of these is true:
                                // The new predicate has a HRTB in a spot where the old
                                // predicate does not (if they both had a HRTB, the previous
                                // match arm would have executed). A HRBT is a 'stricter'
                                // bound than anything else, so we want to keep the newer
                                // predicate (with the HRBT) in place of the old predicate.
                                //
                                // OR
                                //
                                // The old predicate has a region variable where the new
                                // predicate has some other kind of region. An region
                                // variable isn't something we can actually display to a user,
                                // so we choose their new predicate (which doesn't have a region
                                // variable).
                                //
                                // In both cases, we want to remove the old predicate,
                                // from `user_computed_clauses`, and replace it with the new
                                // one. Having both the old and the new
                                // predicate in a `ParamEnv` would confuse `SelectionContext`.
                                //
                                // We're currently in the predicate passed to 'retain',
                                // so we return `false` to remove the old predicate from
                                // `user_computed_clauses`.
                                return false;
                            }
                            (_, ty::ReBound(_, _)) | (ty::ReVar(_), _) => {
                                // This is the opposite situation as the previous arm.
                                // One of these is true:
                                //
                                // The old predicate has a HRTB lifetime in a place where the
                                // new predicate does not.
                                //
                                // OR
                                //
                                // The new predicate has a region variable where the old
                                // predicate has some other type of region.
                                //
                                // We want to leave the old
                                // predicate in `user_computed_clauses`, and skip adding
                                // new_clause to `user_computed_params`.
                                should_add_new = false
                            }
                            _ => {}
                        }
                    }
                }
            }
            true
        });

        if should_add_new {
            user_computed_clauses.insert(new_clause);
        }
    }

    /// This is very similar to `handle_lifetimes`. However, instead of matching `ty::Region`s
    /// to each other, we match `ty::RegionVid`s to `ty::Region`s.
    fn map_vid_to_region<'cx>(
        &self,
        regions: &LegacyRegionConstraintData<'cx>,
    ) -> FxIndexMap<ty::RegionVid, ty::Region<'cx>> {
        let mut vid_map = FxIndexMap::<RegionTarget<'cx>, RegionDeps<'cx>>::default();
        let mut finished_map = FxIndexMap::default();

        for c in regions.constraints.iter().flat_map(|(c, _)| c.iter_outlives()) {
            match c.kind {
                ConstraintKind::VarSubVar => {
                    let sub_vid = c.sub.as_var();
                    let sup_vid = c.sup.as_var();
                    {
                        let deps1 = vid_map.entry(RegionTarget::RegionVid(sub_vid)).or_default();
                        deps1.larger.insert(RegionTarget::RegionVid(sup_vid));
                    }

                    let deps2 = vid_map.entry(RegionTarget::RegionVid(sup_vid)).or_default();
                    deps2.smaller.insert(RegionTarget::RegionVid(sub_vid));
                }
                ConstraintKind::RegSubVar => {
                    let sup_vid = c.sup.as_var();
                    {
                        let deps1 = vid_map.entry(RegionTarget::Region(c.sub)).or_default();
                        deps1.larger.insert(RegionTarget::RegionVid(sup_vid));
                    }

                    let deps2 = vid_map.entry(RegionTarget::RegionVid(sup_vid)).or_default();
                    deps2.smaller.insert(RegionTarget::Region(c.sub));
                }
                ConstraintKind::VarSubReg => {
                    let sub_vid = c.sub.as_var();
                    finished_map.insert(sub_vid, c.sup);
                }
                ConstraintKind::RegSubReg => {
                    {
                        let deps1 = vid_map.entry(RegionTarget::Region(c.sub)).or_default();
                        deps1.larger.insert(RegionTarget::Region(c.sup));
                    }

                    let deps2 = vid_map.entry(RegionTarget::Region(c.sup)).or_default();
                    deps2.smaller.insert(RegionTarget::Region(c.sub));
                }

                ConstraintKind::VarEqVar | ConstraintKind::VarEqReg | ConstraintKind::RegEqReg => {
                    unreachable!()
                }
            }
        }

        while !vid_map.is_empty() {
            let target = *vid_map.keys().next().unwrap();
            let deps = vid_map.swap_remove(&target).unwrap();

            for smaller in deps.smaller.iter() {
                for larger in deps.larger.iter() {
                    match (smaller, larger) {
                        (&RegionTarget::Region(_), &RegionTarget::Region(_)) => {
                            if let IndexEntry::Occupied(v) = vid_map.entry(*smaller) {
                                let smaller_deps = v.into_mut();
                                smaller_deps.larger.insert(*larger);
                                smaller_deps.larger.swap_remove(&target);
                            }

                            if let IndexEntry::Occupied(v) = vid_map.entry(*larger) {
                                let larger_deps = v.into_mut();
                                larger_deps.smaller.insert(*smaller);
                                larger_deps.smaller.swap_remove(&target);
                            }
                        }
                        (&RegionTarget::RegionVid(v1), &RegionTarget::Region(r1)) => {
                            finished_map.insert(v1, r1);
                        }
                        (&RegionTarget::Region(_), &RegionTarget::RegionVid(_)) => {
                            // Do nothing; we don't care about regions that are smaller than vids.
                        }
                        (&RegionTarget::RegionVid(_), &RegionTarget::RegionVid(_)) => {
                            if let IndexEntry::Occupied(v) = vid_map.entry(*smaller) {
                                let smaller_deps = v.into_mut();
                                smaller_deps.larger.insert(*larger);
                                smaller_deps.larger.swap_remove(&target);
                            }

                            if let IndexEntry::Occupied(v) = vid_map.entry(*larger) {
                                let larger_deps = v.into_mut();
                                larger_deps.smaller.insert(*smaller);
                                larger_deps.smaller.swap_remove(&target);
                            }
                        }
                    }
                }
            }
        }

        finished_map
    }

    fn is_param_no_infer(&self, args: GenericArgs<'tcx>) -> bool {
        self.is_of_param(args.type_at(0)) && !args.terms().any(|t| t.has_infer_types())
    }

    pub fn is_of_param(&self, ty: Ty<'tcx>) -> bool {
        match ty.kind() {
            ty::Param(_) => true,
            ty::Alias(_, p @ ty::AliasTy { kind: ty::Projection { .. }, .. }) => {
                self.is_of_param(p.self_ty())
            }
            _ => false,
        }
    }

    fn is_self_referential_projection(&self, p: ty::PolyProjectionClause<'tcx>) -> bool {
        if let Some(ty) = p.term().skip_binder().as_type() {
            matches!(ty.kind(), ty::Alias(_, proj @ ty::AliasTy { kind: ty::Projection { .. }, .. }) if proj == p.skip_binder().projection_term.expect_ty())
        } else {
            false
        }
    }

    fn evaluate_nested_obligations(
        &self,
        ty: Ty<'_>,
        nested: impl Iterator<Item = PredicateObligation<'tcx>>,
        computed_clauses: &mut FxIndexSet<ty::Clause<'tcx>>,
        fresh_preds: &mut FxIndexSet<ty::Predicate<'tcx>>,
        predicates: &mut VecDeque<ty::PolyTraitClause<'tcx>>,
        selcx: &mut SelectionContext<'_, 'tcx>,
    ) -> bool {
        let dummy_cause = ObligationCause::dummy();

        for obligation in nested {
            let is_new_pred =
                fresh_preds.insert(self.clean_pred(selcx.infcx, obligation.predicate));

            // Resolve any inference variables that we can, to help selection succeed
            let predicate = selcx.infcx.deeply_resolve_ignoring_regions(obligation.predicate);

            // We only add a predicate as a user-displayable bound if
            // it involves a generic parameter, and doesn't contain
            // any inference variables.
            //
            // Displaying a bound involving a concrete type (instead of a generic
            // parameter) would be pointless, since it's always true
            // (e.g. u8: Copy)
            // Displaying an inference variable is impossible, since they're
            // an internal compiler detail without a defined visual representation
            //
            // We check this by calling is_of_param on the relevant types
            // from the various possible predicates

            let bound_predicate = predicate.kind();
            match bound_predicate.skip_binder() {
                ty::PredicateKind::Clause(ty::ClauseKind::Trait(p)) => {
                    // Add this to `predicates` so that we end up calling `select`
                    // with it. If this predicate ends up being unimplemented,
                    // then `evaluate_predicates` will handle adding it the `ParamEnv`
                    // if possible.
                    predicates.push_back(bound_predicate.rebind(p));
                }
                ty::PredicateKind::Clause(ty::ClauseKind::HostEffect(c)) => {
                    let p = bound_predicate.rebind(c);
                    if self.is_param_no_infer(p.skip_binder().trait_ref.args) && is_new_pred {
                        self.add_user_clause(computed_clauses, predicate.expect_clause());
                    }
                }
                ty::PredicateKind::Clause(ty::ClauseKind::Projection(p)) => {
                    let p = bound_predicate.rebind(p);
                    debug!(
                        "evaluate_nested_obligations: examining projection predicate {:?}",
                        predicate
                    );

                    // As described above, we only want to display
                    // bounds which include a generic parameter but don't include
                    // an inference variable.
                    // Additionally, we check if we've seen this predicate before,
                    // to avoid rendering duplicate bounds to the user.
                    if self.is_param_no_infer(p.skip_binder().projection_term.args)
                        && !p.term().skip_binder().has_infer_types()
                        && is_new_pred
                    {
                        debug!(
                            "evaluate_nested_obligations: adding projection predicate \
                            to computed_clauses: {:?}",
                            predicate
                        );

                        // Under unusual circumstances, we can end up with a self-referential
                        // projection predicate. For example:
                        // <T as MyType>::Value == <T as MyType>::Value
                        // Not only is displaying this to the user pointless,
                        // having it in the ParamEnv will cause an issue if we try to call
                        // poly_project_and_unify_type on the predicate, since this kind of
                        // predicate will normally never end up in a ParamEnv.
                        //
                        // For these reasons, we ignore these weird predicates,
                        // ensuring that we're able to properly synthesize an auto trait impl
                        if self.is_self_referential_projection(p) {
                            debug!(
                                "evaluate_nested_obligations: encountered a projection
                                 predicate equating a type with itself! Skipping"
                            );
                        } else {
                            self.add_user_clause(computed_clauses, predicate.expect_clause());
                        }
                    }

                    // There are three possible cases when we project a predicate:
                    //
                    // 1. We encounter an error. This means that it's impossible for
                    // our current type to implement the auto trait - there's bound
                    // that we could add to our ParamEnv that would 'fix' this kind
                    // of error, as it's not caused by an unimplemented type.
                    //
                    // 2. We successfully project the predicate (Ok(Some(_))), generating
                    //  some subobligations. We then process these subobligations
                    //  like any other generated sub-obligations.
                    //
                    // 3. We receive an 'ambiguous' result (Ok(None))
                    // If we were actually trying to compile a crate,
                    // we would need to re-process this obligation later.
                    // However, all we care about is finding out what bounds
                    // are needed for our type to implement a particular auto trait.
                    // We've already added this obligation to our computed ParamEnv
                    // above (if it was necessary). Therefore, we don't need
                    // to do any further processing of the obligation.
                    //
                    // Note that we *must* try to project *all* projection predicates
                    // we encounter, even ones without inference variable.
                    // This ensures that we detect any projection errors,
                    // which indicate that our type can *never* implement the given
                    // auto trait. In that case, we will generate an explicit negative
                    // impl (e.g. 'impl !Send for MyType'). However, we don't
                    // try to process any of the generated subobligations -
                    // they contain no new information, since we already know
                    // that our type implements the projected-through trait,
                    // and can lead to weird region issues.
                    //
                    // Normally, we'll generate a negative impl as a result of encountering
                    // a type with an explicit negative impl of an auto trait
                    // (for example, raw pointers have !Send and !Sync impls)
                    // However, through some **interesting** manipulations of the type
                    // system, it's actually possible to write a type that never
                    // implements an auto trait due to a projection error, not a normal
                    // negative impl error. To properly handle this case, we need
                    // to ensure that we catch any potential projection errors,
                    // and turn them into an explicit negative impl for our type.
                    debug!("Projecting and unifying projection predicate {:?}", predicate);

                    match project::poly_project_and_unify_term(selcx, &obligation.with(self.tcx, p))
                    {
                        ProjectAndUnifyResult::MismatchedProjectionTypes(e) => {
                            debug!(
                                "evaluate_nested_obligations: Unable to unify predicate \
                                 '{:?}' '{:?}', bailing out",
                                ty, e
                            );
                            return false;
                        }
                        ProjectAndUnifyResult::Recursive => {
                            debug!("evaluate_nested_obligations: recursive projection predicate");
                            return false;
                        }
                        ProjectAndUnifyResult::Holds(v) => {
                            // We only care about sub-obligations
                            // when we started out trying to unify
                            // some inference variables. See the comment above
                            // for more information
                            if p.term().skip_binder().has_infer_types() {
                                if !self.evaluate_nested_obligations(
                                    ty,
                                    v.into_iter(),
                                    computed_clauses,
                                    fresh_preds,
                                    predicates,
                                    selcx,
                                ) {
                                    return false;
                                }
                            }
                        }
                        ProjectAndUnifyResult::FailedNormalization => {
                            // It's ok not to make progress when have no inference variables -
                            // in that case, we were only performing unification to check if an
                            // error occurred (which would indicate that it's impossible for our
                            // type to implement the auto trait).
                            // However, we should always make progress (either by generating
                            // subobligations or getting an error) when we started off with
                            // inference variables
                            if p.term().skip_binder().has_infer_types() {
                                panic!("Unexpected result when selecting {ty:?} {obligation:?}")
                            }
                        }
                    }
                }
                ty::PredicateKind::Clause(ty::ClauseKind::RegionOutlives(binder)) => {
                    let binder = bound_predicate.rebind(binder);
                    selcx.infcx.enter_forall(binder, |pred| {
                        selcx.infcx.register_region_outlives_constraint(
                            pred,
                            ty::VisibleForLeakCheck::Yes,
                            &dummy_cause,
                        );
                    });
                }
                ty::PredicateKind::Clause(ty::ClauseKind::TypeOutlives(binder)) => {
                    let binder = bound_predicate.rebind(binder);
                    match (
                        binder.no_bound_vars(),
                        binder.map_bound_ref(|pred| pred.0).no_bound_vars(),
                    ) {
                        (None, Some(t_a)) => {
                            selcx.infcx.register_type_outlives_constraint(
                                t_a,
                                selcx.infcx.tcx.lifetimes.re_static,
                                &dummy_cause,
                            );
                        }
                        (Some(ty::OutlivesClause(t_a, r_b)), _) => {
                            selcx.infcx.register_type_outlives_constraint(t_a, r_b, &dummy_cause);
                        }
                        _ => {}
                    };
                }
                ty::PredicateKind::ConstEquate(c1, c2) => {
                    let evaluate = |c: ty::Const<'tcx>| {
                        if let ty::ConstKind::Alias(_, alias_const) = c.kind() {
                            let ct = super::try_evaluate_const(
                                selcx.infcx,
                                c,
                                obligation.param_env,
                                |ty| Ok::<_, !>(ty.skip_norm_wip()),
                            );

                            if let Err(EvaluateConstErr::InvalidConstParamTy(_)) = ct {
                                let span = alias_const.kind.def_span(self.tcx);
                                self.tcx
                                    .dcx()
                                    .emit_err(UnableToConstructConstantValue { span, alias_const });
                            }

                            ct
                        } else {
                            Ok(c)
                        }
                    };

                    match (evaluate(c1), evaluate(c2)) {
                        (Ok(c1), Ok(c2)) => {
                            match selcx.infcx.eq_raw(
                                &obligation.cause,
                                obligation.param_env,
                                DefineOpaqueTypes::Yes,
                                c1,
                                c2,
                            ) {
                                Ok(_) => (),
                                Err(_) => return false,
                            }
                        }
                        _ => return false,
                    }
                }

                // There's not really much we can do with these predicates -
                // we start out with a `ParamEnv` with no inference variables,
                // and these don't correspond to adding any new bounds to
                // the `ParamEnv`.
                ty::PredicateKind::Clause(ty::ClauseKind::WellFormed(..))
                | ty::PredicateKind::Clause(ty::ClauseKind::ConstArgHasType(..))
                | ty::PredicateKind::SelectAssocCandidate(..)
                | ty::PredicateKind::DynCompatible(..)
                | ty::PredicateKind::Subtype(..)
                | ty::PredicateKind::Coerce(..)
                | ty::PredicateKind::Clause(ty::ClauseKind::MaySpec(_))
                | ty::PredicateKind::Clause(ty::ClauseKind::UnstableFeature(_)) => {}
                ty::PredicateKind::Ambiguous => return false,

                // FIXME(generic_const_exprs): you can absolutely add this as a where clauses
                ty::PredicateKind::Clause(ty::ClauseKind::ConstEvaluatable(..)) => return false,

                ty::PredicateKind::Clause(ty::ClauseKind::CompressedTrait(_)) => unreachable!(),
            };
        }
        true
    }

    pub fn clean_pred(
        &self,
        infcx: &InferCtxt<'tcx>,
        p: ty::Predicate<'tcx>,
    ) -> ty::Predicate<'tcx> {
        p.fold_with(&mut TypeFreshener::new(infcx))
    }
}
