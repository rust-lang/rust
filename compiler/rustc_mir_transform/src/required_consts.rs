use rustc_middle::mir::visit::Visitor;
use rustc_middle::mir::{Body, Const, ConstOperand, Location, traversal};
use rustc_middle::ty::{
    self, TyCtxt, TypeSuperVisitable, TypeVisitable, TypeVisitableExt, TypeVisitor,
};
use rustc_span::Span;

pub(super) struct RequiredConstsVisitor<'tcx> {
    required_consts: Vec<ConstOperand<'tcx>>,
}

impl<'tcx> RequiredConstsVisitor<'tcx> {
    pub(super) fn compute_required_consts(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        let mut visitor = RequiredConstsVisitor { required_consts: Vec::new() };
        for (bb, bb_data) in traversal::reverse_postorder(&body) {
            visitor.visit_basic_block_data(bb, bb_data);
        }
        visitor.add_where_clause_consts(tcx, body);
        body.set_required_consts(visitor.required_consts);
    }

    fn add_where_clause_consts(&mut self, tcx: TyCtxt<'tcx>, body: &Body<'tcx>) {
        if !tcx.features().gca_const_items() {
            return;
        }
        let def_id = body.source.def_id();
        let typing_env = body.typing_env(tcx);
        for (clause, span) in tcx.clauses_of(def_id).instantiate_identity(tcx) {
            let mut collector =
                WhereClauseConstCollector { tcx, typing_env, span, required_consts: Vec::new() };
            clause.visit_with(&mut collector);
            self.required_consts.extend(collector.required_consts);
        }
    }
}

impl<'tcx> Visitor<'tcx> for RequiredConstsVisitor<'tcx> {
    fn visit_const_operand(&mut self, constant: &ConstOperand<'tcx>, _: Location) {
        if constant.const_.is_required_const() {
            self.required_consts.push(*constant);
        }
    }
}

struct WhereClauseConstCollector<'tcx> {
    tcx: TyCtxt<'tcx>,
    typing_env: ty::TypingEnv<'tcx>,
    span: Span,
    required_consts: Vec<ConstOperand<'tcx>>,
}

impl<'tcx> TypeVisitor<TyCtxt<'tcx>> for WhereClauseConstCollector<'tcx> {
    fn visit_const(&mut self, ct: ty::Const<'tcx>) {
        if !ct.has_escaping_bound_vars()
            && let ty::ConstKind::Alias(..) = ct.kind()
            && let Ok(normalized) =
                self.tcx.try_normalize_erasing_regions(self.typing_env, ty::Unnormalized::new(ct))
            && let ty::ConstKind::Alias(_, alias) = normalized.kind()
        {
            let ty = alias.type_of(self.tcx).skip_normalization();
            self.required_consts.push(ConstOperand {
                span: self.span,
                user_ty: None,
                const_: Const::Ty(ty, normalized),
            });
        }
        ct.super_visit_with(self);
    }
}
