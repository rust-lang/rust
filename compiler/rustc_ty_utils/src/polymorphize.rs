use std::mem;
use std::ops::ControlFlow;

use rustc_abi::{ExternAbi, Layout, LayoutData};
use rustc_attr_ir::lang_items::LangItem;
use rustc_data_structures::fx::{FxIndexMap, FxIndexSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::mir;
use rustc_middle::mir::visit::Visitor;
use rustc_middle::queries::Providers;
use rustc_middle::query::LocalCrate;
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{
    self, Instance, InstanceKind, ParamTy, Ty, TyCtxt, TypeSuperVisitable, TypeVisitable,
    TypeVisitableExt, TypeVisitor,
};
use tracing::{debug, instrument};

// TODO: this should be used less ad hoc
#[instrument(level = "debug", skip(tcx), ret)]
fn polymorphize_instance<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> Instance<'tcx> {
    if !tcx.sess.opts.unstable_opts.polymorphize {
        return instance;
    }
    let InstanceKind::Item(def_id) = instance.def else {
        return instance;
    };
    if tcx.intrinsic(def_id).is_some() {
        // Intrinsics sometimes do weird stuff with generics, where they are generic
        // but rustc will ICE if they are called with unexpected types.
        // TODO: is there any way this is visible from generic user code that doesn't use intrinsics?
        return instance;
    }
    if !tcx.is_fn_polymorphizable(def_id) {
        return instance;
    }

    let generics = tcx.generics_of(def_id);
    let clauses: Vec<_> = tcx
        .clauses_of(def_id)
        .instantiate_identity(tcx)
        .into_iter()
        .map(|(c, _)| c.skip_norm_wip())
        .collect();
    let args =
        tcx.mk_args_from_iter(instance.args.iter().enumerate().map(
            |(idx, arg)| match arg.kind() {
                ty::GenericArgKind::Type(ty) => {
                    let param_ty = ParamTy::for_def(generics.param_at(idx, tcx));
                    let layout = tcx
                        .layout_of(ty::TypingEnv::fully_monomorphized().as_query_input(ty))
                        .unwrap()
                        .layout;
                    if is_ty_param_polymorphizable(tcx, &clauses, param_ty)
                        // FIXME: pass drop glue in sidecar to relax this
                        && !ty.needs_drop(tcx, ty::TypingEnv::fully_monomorphized())
                        // FIXME: track metadata layout in ParamLayout to relax this
                        && layout.is_sized()
                        // FIXME: figure out how to handle uninhabited types -- should they be erased?
                        // (causes issues with comparing layout inhabitedness w/ opsem inhabitedness)
                        && !layout.uninhabited
                    {
                        let param_layout = make_param_layout(tcx, layout, ty.discriminant_ty(tcx));
                        let erased_ty =
                            tcx.mk_ty_from_kind(ty::Erased(Some(param_ty), param_layout));
                        erased_ty.into()
                    } else {
                        arg
                    }
                }
                ty::GenericArgKind::Lifetime(_) | ty::GenericArgKind::Const(_) => arg,
            },
        ));
    Instance { def: instance.def, args }
}

fn make_param_layout<'tcx>(
    tcx: TyCtxt<'tcx>,
    layout: Layout<'tcx>,
    discr_ty: Ty<'tcx>,
) -> ty::ParamLayout<'tcx> {
    let LayoutData {
        fields: _,
        variants: _,
        backend_repr,
        largest_niche,
        uninhabited: _,
        align,
        size,
        max_repr_align: _,
        unadjusted_abi_align: _,
        trivial_abi,
        randomization_seed: _,
    } = *layout.0.0;
    tcx.mk_param_layout(ty::ParamLayoutData {
        backend_repr,
        largest_niche,
        align,
        size,
        trivial_abi,
        discr_ty,
    })
}

struct PolyTaintBodyVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'tcx mir::Body<'tcx>,
    has_tainting_op: bool,
    mentions: FxIndexSet<LocalDefId>,
}

impl<'tcx> PolyTaintBodyVisitor<'tcx> {
    fn handle_mention(&mut self, def_id: DefId) {
        if let Some(d) = def_id.as_local() {
            self.mentions.insert(d);
        } else {
            self.has_tainting_op = self.has_tainting_op || !self.tcx.is_fn_polymorphizable(def_id);
        }
    }
}

impl<'tcx> Visitor<'tcx> for PolyTaintBodyVisitor<'tcx> {
    fn visit_rvalue(&mut self, rvalue: &mir::Rvalue<'tcx>, location: mir::Location) {
        match rvalue {
            mir::Rvalue::Cast(
                mir::CastKind::PointerCoercion(
                    PointerCoercion::ReifyFnPointer(_) | PointerCoercion::ClosureFnPointer(_),
                    _,
                ),
                operand,
                _,
            ) => {
                let operand_ty = operand.ty(&self.body.local_decls, self.tcx);
                if operand_ty.has_param() {
                    // taint when a function that is generic or mentions a generic
                    // is coerced to a fnptr
                    self.has_tainting_op = true;
                }
            }
            mir::Rvalue::Discriminant(place) => {
                if matches!(place.ty(&self.body.local_decls, self.tcx).ty.kind(), ty::Param(..)) {
                    // FIXME: this is overly conservative since we taint the whole function
                    // rather than just the parameter. however, the goal is to not taint at all
                    // and rather pass the discriminant value at runtime to support this read
                    self.has_tainting_op = true;
                }
            }
            _ => {}
        }
        self.super_rvalue(rvalue, location)
    }

    fn visit_ty(&mut self, ty: Ty<'tcx>, _: mir::visit::TyContext) {
        let tcx = self.tcx;
        let typing_env = self.body.typing_env(self.tcx);
        match ty.kind() {
            &ty::FnDef(raw_def_id, args) if args.has_param() => {
                if tcx.trait_of_assoc(raw_def_id).is_some() {
                    if let Ok(args) = tcx
                        .try_normalize_erasing_regions(typing_env, ty::Unnormalized::new_wip(args))
                        && let args = args.no_bound_vars().unwrap()
                        && let Ok(Some(instance)) =
                            Instance::try_resolve(self.tcx, typing_env, raw_def_id, args)
                        && let InstanceKind::Item(def_id) = instance.def
                    {
                        self.handle_mention(def_id)
                    } else {
                        debug!("tainting due to inability to resolve instance for {ty:?}");
                        self.has_tainting_op = true;
                    }
                } else {
                    self.handle_mention(raw_def_id)
                }
            }
            // FIXME: what if it just mentions a generic FnPtr but didn't do the actual cast?
            _ => {}
        }
        self.super_ty(ty)
    }
}

struct PolyTaintSigVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
}

impl<'tcx> PolyTaintSigVisitor<'tcx> {
    fn visit_abi(&self, abi: ExternAbi) -> ControlFlow<()> {
        if !abi.is_rustic_abi() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

impl<'tcx> TypeVisitor<TyCtxt<'tcx>> for PolyTaintSigVisitor<'tcx> {
    type Result = ControlFlow<()>;

    fn visit_ty(&mut self, t: Ty<'tcx>) -> Self::Result {
        match t.kind() {
            &ty::FnDef(def_id, _) => {
                self.visit_abi(self.tcx.fn_sig(def_id).skip_binder().abi())?;
            }
            ty::FnPtr(_, sig_kind) => {
                self.visit_abi(sig_kind.abi())?;
            }
            _ => {}
        }
        t.super_visit_with(self)
    }
}

#[instrument(level = "debug", skip(tcx))]
fn check_fn_sig_tainting<'tcx>(tcx: TyCtxt<'tcx>, def_id: LocalDefId) -> ControlFlow<()> {
    let fn_sig = match tcx.def_kind(def_id) {
        DefKind::Fn | DefKind::AssocFn => tcx.fn_sig(def_id),
        // FIXME: this will be no longer valid if closures ever have non-rustic ABIs
        // or (more likely) we check for other things in the PolyTaintSigVisitor
        DefKind::Closure | DefKind::SyntheticCoroutineBody => return ControlFlow::Continue(()),
        kind => panic!("unexpected defkind {kind:?} for {def_id:?}"),
    };
    let mut visitor = PolyTaintSigVisitor { tcx };
    visitor.visit_abi(fn_sig.skip_binder().abi())?;
    fn_sig.skip_binder().visit_with(&mut visitor)
}

// FIXME: is this efficient enough? also should we use existing code like Sccs?
// FIXME: what about weird cases like tainted functions passed as fnptrs/closures into
// generic functions - are bad cases possible?
#[instrument(level = "debug", skip(tcx), ret)]
fn compute_polymorphizable_fns<'tcx>(tcx: TyCtxt<'tcx>, _: LocalCrate) -> FxIndexSet<DefId> {
    let all_fns: FxIndexSet<_> =
        tcx.mir_keys(()).iter().copied().filter(|d| tcx.def_kind(*d).is_fn_like()).collect();
    let mut tainted = FxIndexSet::default();
    let mut mentioned_by = FxIndexMap::<LocalDefId, FxIndexSet<LocalDefId>>::default();
    for &def_id in &all_fns {
        let body = tcx.instance_mir(ty::InstanceKind::Item(def_id.into()));
        let mut visitor = PolyTaintBodyVisitor {
            tcx,
            body,
            has_tainting_op: false,
            mentions: FxIndexSet::default(),
        };
        visitor.visit_body(body);
        if visitor.has_tainting_op || check_fn_sig_tainting(tcx, def_id).is_break() {
            tainted.insert(def_id);
        }
        for m in visitor.mentions {
            mentioned_by.entry(m).or_default().insert(def_id);
        }
    }

    let mut changed = tainted.clone();
    while !changed.is_empty() {
        let queue = mem::take(&mut changed);
        for t in queue {
            for d in mentioned_by.get(&t).into_iter().flatten() {
                if tainted.insert(*d) {
                    changed.insert(*d);
                }
            }
        }
    }

    all_fns.difference(&tainted).map(|d| d.to_def_id()).collect()
}

#[instrument(level = "debug", ret, skip(tcx))]
fn is_ty_param_polymorphizable<'tcx>(
    tcx: TyCtxt<'tcx>,
    clauses: &[ty::Clause<'tcx>],
    param_ty: ParamTy,
) -> bool {
    for clause in clauses {
        // FIXME: is skip_binder appropriate?
        match clause.kind().skip_binder() {
            ty::ClauseKind::Trait(trait_predicate) => {
                let is_for_param = trait_predicate.self_ty().is_param(param_ty.index);
                if is_for_param && tcx.is_lang_item(trait_predicate.def_id(), LangItem::Sized) {
                    // FIXME: what about rest of Sized hierarchy?
                    debug!("found Sized bound -> doesn't matter");
                } else if has_param(param_ty, trait_predicate) {
                    debug!("polymorphization disqualified by {clause:?}");
                    return false;
                }
            }
            ty::ClauseKind::Projection(projection_predicate) => {
                if has_param(param_ty, projection_predicate) {
                    debug!("polymorphization disqualified by {clause:?}");
                    return false;
                }
            }
            ty::ClauseKind::ConstArgHasType(_, ty) => {
                if has_param(param_ty, ty) {
                    debug!("polymorphization disqualified by {clause:?}");
                    return false;
                }
            }
            // TODO: maybe disqualify T: 'static since that's needed for TypeId on stable?
            // might allow ignoring TypeId for now without breaking stuff.
            ty::ClauseKind::RegionOutlives(..)
            | ty::ClauseKind::TypeOutlives(..)
            | ty::ClauseKind::WellFormed(..)
            | ty::ClauseKind::HostEffect(..)
            | ty::ClauseKind::ConstEvaluatable(..)
            | ty::ClauseKind::UnstableFeature(..)
            | ty::ClauseKind::CompressedTrait(..) => {}
        }
    }
    true
}

fn has_param<'tcx, T: TypeVisitable<TyCtxt<'tcx>>>(param_ty: ParamTy, t: T) -> bool {
    t.visit_with(&mut HasParamVisitor { param_ty }).is_break()
}

struct HasParamVisitor {
    param_ty: ParamTy,
}

impl<'tcx> TypeVisitor<TyCtxt<'tcx>> for HasParamVisitor {
    type Result = ControlFlow<()>;

    fn visit_ty(&mut self, t: Ty<'tcx>) -> Self::Result {
        if t.is_param(self.param_ty.index) {
            return ControlFlow::Break(());
        }
        t.super_visit_with(self)
    }
}

pub(crate) fn provide(providers: &mut Providers) {
    providers.polymorphize_instance = polymorphize_instance;
    providers.polymorphizable_fns = compute_polymorphizable_fns;
}
