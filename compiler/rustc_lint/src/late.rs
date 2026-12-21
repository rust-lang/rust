//! Implementation of the late lint pass.
//!
//! The late lint pass Works on HIR nodes, towards the end of analysis (after
//! borrow checking, etc.). These lints have full type information available.

use std::any::Any;

use rustc_data_structures::sync::par_join;
use rustc_hir::def_id::{LocalDefId, LocalModId};
use rustc_hir::intravisit::Visitor as _;
use rustc_hir::{self as hir, AmbigArg, HirId, intravisit as hir_visit};
use rustc_lint_defs::LintPass;
use rustc_middle::hir::nested_filter;
use rustc_middle::ty::{self, TyCtxt};
use rustc_session::Session;
use rustc_span::def_id::CRATE_MOD_ID;
use rustc_span::{Span, bug};
use tracing::debug;

use crate::passes::LateLintPassObject;
use crate::{LateContext, LateLintPass, LintStore, is_lint_pass_required};

/// Extract the [`LintStore`] from [`Session`].
///
/// This function exists because [`Session::lint_store`] is type-erased.
pub fn unerased_lint_store(sess: &Session) -> &LintStore {
    let store: &dyn Any = sess.lint_store.as_deref().unwrap();
    store.downcast_ref().unwrap()
}

macro_rules! lint_callback { ($cx:expr, $f:ident, $($args:expr),*) => ({
    $cx.pass.$f(&$cx.context, $($args),*);
}) }

/// Implements the AST traversal for late lint passes. `T` provides the
/// `check_*` methods.
struct LateContextAndPass<'tcx, T: LateLintPass<'tcx>> {
    context: LateContext<'tcx>,
    pass: T,

    /// Rustdoc parses functions which are behind failing `#[cfg]` checks and may not pass
    /// type checking. See: <https://github.com/rust-lang/rust/pull/73566>
    /// Inlined from the session variables to avoid the indirection and cache pressure in the
    /// lint visitor.
    actually_rustdoc: bool,

    /// Which nested items are left to the `lint_item` query.
    split: Split,
}

#[derive(Copy, Clone, PartialEq)]
enum Split {
    No,
    /// All of them, for `lint_mod`.
    All,
    /// The associated items of this impl or trait.
    AssocItemsOf(LocalDefId),
}

impl<'tcx, T: LateLintPass<'tcx>> LateContextAndPass<'tcx, T> {
    /// Merge the lints specified by any lint attributes into the
    /// current lint context, call the provided function, then reset the
    /// lints in effect to their previous state.
    fn with_lint_attrs<F>(&mut self, id: HirId, f: F)
    where
        F: FnOnce(&mut Self),
    {
        let attrs = self.context.tcx.hir_attrs(id);
        let prev = self.context.last_node_with_lint_attrs;
        self.context.last_node_with_lint_attrs = id;
        debug!("late context: enter_attrs({:?})", attrs);
        lint_callback!(self, check_attributes, attrs);
        for attr in attrs {
            lint_callback!(self, check_attribute, attr);
        }
        f(self);
        debug!("late context: exit_attrs({:?})", attrs);
        lint_callback!(self, check_attributes_post, attrs);
        self.context.last_node_with_lint_attrs = prev;
    }

    fn with_param_env<F>(&mut self, id: hir::OwnerId, f: F)
    where
        F: FnOnce(&mut Self),
    {
        let old_param_env = self.context.param_env;
        self.context.param_env = self.context.tcx.param_env(id);
        f(self);
        self.context.param_env = old_param_env;
    }

    fn lint_assoc_item_separately(&self, id: LocalDefId) -> bool {
        let separate = self.split == Split::AssocItemsOf(self.context.tcx.local_parent(id));
        if separate {
            self.context.tcx.ensure_ok().lint_item(id);
        }
        separate
    }

    fn process_mod(&mut self, module: &'tcx hir::Mod<'tcx>, id: LocalModId) {
        lint_callback!(self, check_mod, module, id);
        hir_visit::walk_mod(self, module);
    }
}

impl<'tcx, T: LateLintPass<'tcx>> hir_visit::Visitor<'tcx> for LateContextAndPass<'tcx, T> {
    type NestedFilter = nested_filter::All;

    /// Because lints are scoped lexically, we want to walk nested
    /// items in the context of the outer item, so enable
    /// deep-walking.
    fn maybe_tcx(&mut self) -> Self::MaybeTyCtxt {
        self.context.tcx
    }

    fn visit_nested_item(&mut self, id: hir::ItemId) {
        if self.split == Split::All {
            self.context.tcx.ensure_ok().lint_item(id.owner_id.def_id);
        } else {
            self.visit_item(self.context.tcx.hir_item(id));
        }
    }

    fn visit_nested_trait_item(&mut self, id: hir::TraitItemId) {
        if !self.lint_assoc_item_separately(id.owner_id.def_id) {
            self.visit_trait_item(self.context.tcx.hir_trait_item(id));
        }
    }

    fn visit_nested_impl_item(&mut self, id: hir::ImplItemId) {
        if !self.lint_assoc_item_separately(id.owner_id.def_id) {
            self.visit_impl_item(self.context.tcx.hir_impl_item(id));
        }
    }

    fn visit_nested_body(&mut self, body_id: hir::BodyId) {
        let old_enclosing_body = self.context.enclosing_body.replace(body_id);
        let old_typeck_results = self.context.typeck_results;

        // The body and typeck results are also set in `visit_fn`.
        // Only fetch the results if this is for a new body.
        if old_enclosing_body != Some(body_id) && !self.actually_rustdoc {
            let typeck_results = self.context.tcx.typeck_body(body_id);

            // To avoid ICE, skip visiting the body if the typeck_results is tainted.
            if typeck_results.tainted_by_errors.is_some() {
                self.context.enclosing_body = old_enclosing_body;
                self.context.typeck_results = old_typeck_results;
                return;
            }
            self.context.typeck_results = Some(typeck_results);
        }

        let body = self.context.tcx.hir_body(body_id);
        self.visit_body(body);
        self.context.enclosing_body = old_enclosing_body;
        self.context.typeck_results = old_typeck_results;
    }

    fn visit_param(&mut self, param: &'tcx hir::Param<'tcx>) {
        self.with_lint_attrs(param.hir_id, |cx| {
            hir_visit::walk_param(cx, param);
        });
    }

    fn visit_body(&mut self, body: &hir::Body<'tcx>) {
        lint_callback!(self, check_body, body);
        hir_visit::walk_body(self, body);
        lint_callback!(self, check_body_post, body);
    }

    fn visit_item(&mut self, it: &'tcx hir::Item<'tcx>) {
        let generics = self.context.generics.take();
        self.context.generics = it.kind.generics();
        let old_typeck_results = self.context.typeck_results.take();
        let old_enclosing_body = self.context.enclosing_body.take();
        self.with_lint_attrs(it.hir_id(), |cx| {
            cx.with_param_env(it.owner_id, |cx| {
                lint_callback!(cx, check_item, it);
                hir_visit::walk_item(cx, it);
                lint_callback!(cx, check_item_post, it);
            });
        });
        self.context.enclosing_body = old_enclosing_body;
        self.context.typeck_results = old_typeck_results;
        self.context.generics = generics;
    }

    fn visit_foreign_item(&mut self, it: &'tcx hir::ForeignItem<'tcx>) {
        self.with_lint_attrs(it.hir_id(), |cx| {
            cx.with_param_env(it.owner_id, |cx| {
                lint_callback!(cx, check_foreign_item, it);
                hir_visit::walk_foreign_item(cx, it);
            });
        })
    }

    fn visit_pat(&mut self, p: &'tcx hir::Pat<'tcx>) {
        lint_callback!(self, check_pat, p);
        hir_visit::walk_pat(self, p);
    }

    fn visit_lit(&mut self, hir_id: HirId, lit: hir::Lit, is_negated_pat: bool) {
        lint_callback!(self, check_lit, hir_id, lit, is_negated_pat);
    }

    fn visit_expr_field(&mut self, field: &'tcx hir::ExprField<'tcx>) {
        self.with_lint_attrs(field.hir_id, |cx| hir_visit::walk_expr_field(cx, field))
    }

    fn visit_expr(&mut self, e: &'tcx hir::Expr<'tcx>) {
        self.with_lint_attrs(e.hir_id, |cx| {
            lint_callback!(cx, check_expr, e);
            hir_visit::walk_expr(cx, e);
            lint_callback!(cx, check_expr_post, e);
        })
    }

    fn visit_stmt(&mut self, s: &'tcx hir::Stmt<'tcx>) {
        // See `EarlyContextAndPass::visit_stmt` for an explanation
        // of why we call `walk_stmt` outside of `with_lint_attrs`
        self.with_lint_attrs(s.hir_id, |cx| {
            lint_callback!(cx, check_stmt, s);
        });
        hir_visit::walk_stmt(self, s);
    }

    fn visit_fn(
        &mut self,
        fk: hir_visit::FnKind<'tcx>,
        decl: &'tcx hir::FnDecl<'tcx>,
        body_id: hir::BodyId,
        span: Span,
        id: LocalDefId,
    ) {
        // Wrap in typeck results here, not just in visit_nested_body,
        // in order for `check_fn` to be able to use them.
        let old_enclosing_body = self.context.enclosing_body.replace(body_id);
        let old_typeck_results = self.context.typeck_results;
        if !self.actually_rustdoc {
            let typeck_results = self.context.tcx.typeck_body(body_id);

            // To avoid ICE, skip visiting the body if the typeck_results is tainted.
            if typeck_results.tainted_by_errors.is_some() {
                self.context.enclosing_body = old_enclosing_body;
                self.context.typeck_results = old_typeck_results;
                return;
            }

            self.context.typeck_results = Some(typeck_results);
        }
        let body = self.context.tcx.hir_body(body_id);
        lint_callback!(self, check_fn, fk, decl, body, span, id);
        hir_visit::walk_fn(self, fk, decl, body_id, id);
        self.context.enclosing_body = old_enclosing_body;
        self.context.typeck_results = old_typeck_results;
    }

    fn visit_variant_data(&mut self, s: &'tcx hir::VariantData<'tcx>) {
        hir_visit::walk_struct_def(self, s);
    }

    fn visit_field_def(&mut self, s: &'tcx hir::FieldDef<'tcx>) {
        self.with_lint_attrs(s.hir_id, |cx| {
            lint_callback!(cx, check_field_def, s);
            hir_visit::walk_field_def(cx, s);
        })
    }

    fn visit_variant(&mut self, v: &'tcx hir::Variant<'tcx>) {
        self.with_lint_attrs(v.hir_id, |cx| {
            lint_callback!(cx, check_variant, v);
            hir_visit::walk_variant(cx, v);
        })
    }

    fn visit_ty(&mut self, t: &'tcx hir::Ty<'tcx, AmbigArg>) {
        lint_callback!(self, check_ty, t);
        hir_visit::walk_ty(self, t);
    }

    fn visit_mod(&mut self, m: &'tcx hir::Mod<'tcx>, _: Span, id: LocalModId) {
        if !self.context.only_module {
            self.process_mod(m, id);
        }
    }

    fn visit_local(&mut self, l: &'tcx hir::LetStmt<'tcx>) {
        self.with_lint_attrs(l.hir_id, |cx| {
            lint_callback!(cx, check_local, l);
            hir_visit::walk_local(cx, l);
        })
    }

    fn visit_block(&mut self, b: &'tcx hir::Block<'tcx>) {
        lint_callback!(self, check_block, b);
        hir_visit::walk_block(self, b);
        lint_callback!(self, check_block_post, b);
    }

    fn visit_arm(&mut self, a: &'tcx hir::Arm<'tcx>) {
        self.with_lint_attrs(a.hir_id, |cx| {
            lint_callback!(cx, check_arm, a);
            hir_visit::walk_arm(cx, a);
        })
    }

    fn visit_generic_param(&mut self, p: &'tcx hir::GenericParam<'tcx>) {
        lint_callback!(self, check_generic_param, p);
        hir_visit::walk_generic_param(self, p);
    }

    fn visit_generics(&mut self, g: &'tcx hir::Generics<'tcx>) {
        lint_callback!(self, check_generics, g);
        hir_visit::walk_generics(self, g);
    }

    fn visit_where_predicate(&mut self, p: &'tcx hir::WherePredicate<'tcx>) {
        hir_visit::walk_where_predicate(self, p);
    }

    fn visit_poly_trait_ref(&mut self, t: &'tcx hir::PolyTraitRef<'tcx>) {
        lint_callback!(self, check_poly_trait_ref, t);
        hir_visit::walk_poly_trait_ref(self, t);
    }

    fn visit_trait_item(&mut self, trait_item: &'tcx hir::TraitItem<'tcx>) {
        let generics = self.context.generics.take();
        self.context.generics = Some(trait_item.generics);
        self.with_lint_attrs(trait_item.hir_id(), |cx| {
            cx.with_param_env(trait_item.owner_id, |cx| {
                lint_callback!(cx, check_trait_item, trait_item);
                hir_visit::walk_trait_item(cx, trait_item);
            });
        });
        self.context.generics = generics;
    }

    fn visit_impl_item(&mut self, impl_item: &'tcx hir::ImplItem<'tcx>) {
        let generics = self.context.generics.take();
        self.context.generics = Some(impl_item.generics);
        self.with_lint_attrs(impl_item.hir_id(), |cx| {
            cx.with_param_env(impl_item.owner_id, |cx| {
                lint_callback!(cx, check_impl_item, impl_item);
                hir_visit::walk_impl_item(cx, impl_item);
                lint_callback!(cx, check_impl_item_post, impl_item);
            });
        });
        self.context.generics = generics;
    }

    fn visit_lifetime(&mut self, lt: &'tcx hir::Lifetime) {
        hir_visit::walk_lifetime(self, lt);
    }

    fn visit_path(&mut self, p: &hir::Path<'tcx>, id: HirId) {
        lint_callback!(self, check_path, p, id);
        hir_visit::walk_path(self, p);
    }
}

// Combines multiple lint passes into a single pass, at runtime. Each
// `check_foo` method in `$methods` within this pass simply calls `check_foo`
// once per `$pass`. Compare with `declare_combined_late_lint_pass`, which is
// similar, but combines lint passes at compile time.
struct RuntimeCombinedLateLintPass<'tcx> {
    passes: Vec<LateLintPassObject<'tcx>>,
}

#[allow(rustc::lint_pass_impl_without_macro)]
impl LintPass for RuntimeCombinedLateLintPass<'_> {
    fn name(&self) -> &'static str {
        panic!()
    }
    fn get_lints(&self) -> crate::LintVec {
        panic!()
    }
}

macro_rules! impl_late_lint_pass {
    ([], [$($(#[$attr:meta])* fn $f:ident($($param:ident: $arg:ty),*);)*]) => {
        impl<'tcx> LateLintPass<'tcx> for RuntimeCombinedLateLintPass<'tcx> {
            $(fn $f(&mut self, context: &LateContext<'tcx>, $($param: $arg),*) {
                for pass in self.passes.iter_mut() {
                    pass.$f(context, $($param),*);
                }
            })*
        }
    };
}

crate::late_lint_methods!(impl_late_lint_pass, []);

pub fn late_lint_mod<'tcx, T: LateLintPass<'tcx> + 'tcx>(
    tcx: TyCtxt<'tcx>,
    mod_id: LocalModId,
    builtin_lints: T,
) {
    let context = LateContext {
        tcx,
        enclosing_body: None,
        typeck_results: None,
        param_env: ty::ParamEnv::empty(),
        effective_visibilities: tcx.effective_visibilities(()),
        last_node_with_lint_attrs: tcx.local_def_id_to_hir_id(mod_id),
        generics: None,
        only_module: true,
    };

    let skippable_lints = tcx.skippable_lints(());
    let store = unerased_lint_store(tcx.sess);
    let required =
        |pass: &LateLintPassObject<'tcx>| is_lint_pass_required(skippable_lints, &pass.get_lints());

    // Note: `passes` is often empty. In that case, it's faster to run
    // `builtin_lints` directly rather than bundling it up into the
    // `RuntimeCombinedLateLintPass`.
    let mut passes: Vec<_> =
        store.late_lint_mod_passes.iter().map(|mk_pass| mk_pass(tcx)).filter(required).collect();
    // The builtin lints and the passes registered for items keep no state between items, so
    // they can run on each item separately. This is not known for the others.
    let split = if passes.is_empty() && tcx.item_checks_enabled() { Split::All } else { Split::No };
    passes.extend(store.late_lint_item_passes.iter().map(|mk_pass| mk_pass(tcx)).filter(required));
    let builtin_lints_must_run = is_lint_pass_required(skippable_lints, &builtin_lints.get_lints());
    if passes.is_empty() {
        if builtin_lints_must_run {
            late_lint_mod_inner(tcx, mod_id, context, builtin_lints, split);
        }
    } else {
        if builtin_lints_must_run {
            passes.push(Box::new(builtin_lints) as Box<dyn LateLintPass<'tcx>>);
        }
        let pass = RuntimeCombinedLateLintPass { passes };
        late_lint_mod_inner(tcx, mod_id, context, pass, split);
    }
}

/// Lints a single item for `late_lint_mod`.
pub fn late_lint_item<'tcx, T: LateLintPass<'tcx> + 'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    builtin_lints: T,
) {
    let context = LateContext {
        tcx,
        enclosing_body: None,
        typeck_results: None,
        param_env: ty::ParamEnv::empty(),
        effective_visibilities: tcx.effective_visibilities(()),
        last_node_with_lint_attrs: tcx.local_def_id_to_hir_id(def_id),
        generics: None,
        only_module: true,
    };
    // `late_lint_mod` checks that the passes that are required are these.
    let skippable_lints = tcx.skippable_lints(());
    let mut passes: Vec<_> = unerased_lint_store(tcx.sess)
        .late_lint_item_passes
        .iter()
        .map(|mk_pass| mk_pass(tcx))
        .filter(|pass| is_lint_pass_required(skippable_lints, &pass.get_lints()))
        .collect();
    if passes.is_empty() {
        if is_lint_pass_required(skippable_lints, &builtin_lints.get_lints()) {
            lint_item_with(tcx, def_id, context, builtin_lints);
        }
    } else {
        if is_lint_pass_required(skippable_lints, &builtin_lints.get_lints()) {
            passes.push(Box::new(builtin_lints) as Box<dyn LateLintPass<'tcx>>);
        }
        lint_item_with(tcx, def_id, context, RuntimeCombinedLateLintPass { passes });
    }
}

fn lint_item_with<'tcx, T: LateLintPass<'tcx>>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    context: LateContext<'tcx>,
    pass: T,
) {
    let split = Split::AssocItemsOf(def_id);
    let mut cx = LateContextAndPass { context, pass, actually_rustdoc: false, split };
    match tcx.hir_node_by_def_id(def_id) {
        hir::Node::Item(item) => cx.visit_item(item),
        hir::Node::TraitItem(item) => cx.visit_trait_item(item),
        hir::Node::ImplItem(item) => cx.visit_impl_item(item),
        node => bug!("unexpected node {node:?}"),
    }
}

fn late_lint_mod_inner<'tcx, T: LateLintPass<'tcx>>(
    tcx: TyCtxt<'tcx>,
    mod_id: LocalModId,
    context: LateContext<'tcx>,
    pass: T,
    split: Split,
) {
    let mut cx = LateContextAndPass::<'tcx, T> {
        context,
        pass,
        actually_rustdoc: tcx.sess.opts.actually_rustdoc,
        split,
    };

    let (module, _span) = tcx.hir_get_module(mod_id);

    cx.with_lint_attrs(mod_id.into(), |cx| {
        // There is no module lint that will have the crate itself as an item, so check it here.
        if mod_id == CRATE_MOD_ID {
            lint_callback!(cx, check_crate,);
        }

        cx.process_mod(module, mod_id);

        if mod_id == CRATE_MOD_ID {
            lint_callback!(cx, check_crate_post,);
        }
    });
}

fn late_lint_crate<'tcx>(tcx: TyCtxt<'tcx>) {
    let skippable_lints = tcx.skippable_lints(());

    // Note: `passes` is often empty after filtering.
    let passes: Vec<_> = unerased_lint_store(tcx.sess)
        .late_lint_passes
        .iter()
        .map(|mk_pass| mk_pass(tcx))
        .filter(|pass| is_lint_pass_required(skippable_lints, &pass.get_lints()))
        .collect();
    if passes.is_empty() {
        return;
    }

    let context = LateContext {
        tcx,
        enclosing_body: None,
        typeck_results: None,
        param_env: ty::ParamEnv::empty(),
        effective_visibilities: tcx.effective_visibilities(()),
        last_node_with_lint_attrs: hir::CRATE_HIR_ID,
        generics: None,
        only_module: false,
    };

    let pass = RuntimeCombinedLateLintPass { passes };
    let mut cx = LateContextAndPass {
        context,
        pass,
        actually_rustdoc: tcx.sess.opts.actually_rustdoc,
        split: Split::No,
    };

    // Visit the whole crate.
    cx.with_lint_attrs(hir::CRATE_HIR_ID, |cx| {
        // Since the root module isn't visited as an item (because it isn't an
        // item), warn for it here.
        lint_callback!(cx, check_crate,);
        tcx.hir_walk_toplevel_module(cx);
        lint_callback!(cx, check_crate_post,);
    })
}

/// Performs lint checking on a crate.
pub fn check_crate<'tcx>(tcx: TyCtxt<'tcx>) {
    par_join(
        || {
            tcx.sess.time("crate_lints", || {
                // Run whole crate non-incremental lints
                late_lint_crate(tcx);
            });
        },
        || {
            tcx.sess.time("module_lints", || {
                // Run per-module lints
                tcx.par_hir_for_each_module(|module| tcx.ensure_ok().lint_mod(module));
            });
        },
    );
}
