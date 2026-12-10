use std::collections::hash_map::Entry;

use rustc_type_ir::inherent::*;
use rustc_type_ir::solve::{Goal, QueryInput};
use rustc_type_ir::{
    self as ty, Canonical, CanonicalParamEnvCacheEntry, CanonicalVarKind, CanonicalizerState,
    Const, Flags, InferCtxtLike, Interner, PlaceholderConst, PlaceholderRegion, PlaceholderType,
    PredicateProxy, Region, TypeFlags, TypeFoldable, TypeFolder, TypeSuperFoldable,
    TypeVisitableExt, TypingMode, TypingModeEqWrapper,
};

use crate::delegate::SolverDelegate;

/// Does this have infer/placeholder/param, free regions or ReErased?
// We're explicitly checking for fresh types and consts to trigger an
// assert if they ever leak into the trait solver. They should never
// exist with the new solver.
const NEEDS_CANONICAL: TypeFlags = TypeFlags::from_bits(
    TypeFlags::HAS_INFER.bits()
        | TypeFlags::HAS_PLACEHOLDER.bits()
        | TypeFlags::HAS_PARAM.bits()
        | TypeFlags::HAS_FREE_REGIONS.bits()
        | TypeFlags::HAS_RE_ERASED.bits()
        | TypeFlags::HAS_TY_FRESH.bits()
        | TypeFlags::HAS_CT_FRESH.bits(),
)
.unwrap();

#[derive(Debug, Clone, Copy)]
enum CanonicalizeInputKind {
    /// When canonicalizing the `param_env`, we keep `'static` as merging
    /// trait candidates relies on it when deciding whether a where-bound
    /// is trivial.
    ParamEnv,
    /// When canonicalizing predicates, we don't keep `'static`.
    Predicate,
}

/// Whether we're canonicalizing a query input or the query response.
///
/// When canonicalizing an input we're in the context of the caller
/// while canonicalizing the response happens in the context of the
/// query.
#[derive(Debug, Clone, Copy)]
enum CanonicalizeMode {
    Input(CanonicalizeInputKind),
    /// FIXME: We currently return region constraints referring to
    /// placeholders and inference variables from a binder instantiated
    /// inside of the query.
    ///
    /// In the long term we should eagerly deal with these constraints
    /// inside of the query and only propagate constraints which are
    /// actually nameable by the caller.
    Response {
        /// The highest universe nameable by the caller.
        ///
        /// All variables in a universe nameable by the caller get mapped
        /// to the root universe in the response and then mapped back to
        /// their correct universe when applying the query response in the
        /// context of the caller.
        ///
        /// This doesn't work for universes created inside of the query so
        /// we do remember their universe in the response.
        max_input_universe: ty::UniverseIndex,
    },
}

pub(crate) struct Canonicalizer<'a, D: SolverDelegate<Interner = I>, I: Interner> {
    delegate: &'a D,

    canonicalize_mode: CanonicalizeMode,

    // Mutable fields.
    state: Box<CanonicalizerState<I>>,
}

impl<'a, D: SolverDelegate<Interner = I>, I: Interner> Canonicalizer<'a, D, I> {
    fn new(delegate: &'a D, canonicalize_mode: CanonicalizeMode) -> Self {
        Canonicalizer { delegate, canonicalize_mode, state: delegate.obtain_canonicalizer_state() }
    }

    pub(crate) fn canonicalize_response<T: TypeFoldable<I>>(
        delegate: &'a D,
        max_input_universe: ty::UniverseIndex,
        value: T,
    ) -> Canonical<I, T> {
        if !value.has_type_flags(NEEDS_CANONICAL) {
            let var_kinds = Default::default();
            return Canonical { max_universe: ty::UniverseIndex::ROOT, var_kinds, value };
        }

        let mut canonicalizer =
            Canonicalizer::new(delegate, CanonicalizeMode::Response { max_input_universe });
        let value = value.fold_with(&mut canonicalizer);
        debug_assert!(!value.has_infer(), "unexpected infer in {value:?}");
        debug_assert!(!value.has_placeholders(), "unexpected placeholders in {value:?}");

        // When canonicalizing a response we map a universe already entered by the caller to the
        // root universe and only return useful universe information for placeholders and inference
        // variables created inside of the query.
        //
        // See the rustc-dev-guide section about how we deal with universes during canonicalization
        // in the new solver.
        let mut max_universe = ty::UniverseIndex::ROOT;
        for var_kind in canonicalizer.state.var_kinds.iter_mut() {
            let uv = var_kind.universe();
            let new_uv =
                ty::UniverseIndex::from(uv.index().saturating_sub(max_input_universe.index()));
            *var_kind = var_kind.with_updated_universe(new_uv);
            if new_uv > max_universe {
                max_universe = new_uv;
            }
        }
        let var_kinds = delegate.cx().mk_canonical_var_kinds(&canonicalizer.state.var_kinds);

        // We have finished with this canonicalizer and can return its state to the delegate for
        // later reuse.
        delegate.release_canonicalizer_state(canonicalizer.state);

        Canonical { max_universe, var_kinds, value }
    }

    /// Canonicalizes the goal remembering the original values for each bound variable.
    ///
    /// This expects `goal` and `opaque_types` to be eager resolved.
    ///
    /// When canonicalizing query inputs, we keep `'static` in the `param_env`
    /// but erase it everywhere else. We generally don't want to depend on region
    /// identity, so while it should not matter whether `'static` is kept in the
    /// value or opaque type storage as well, this prevents us from accidentally
    /// relying on it in the future.
    ///
    /// We want to keep the option of canonicalizing `'static` to an existential
    /// variable in the future by changing the way we detect global where-bounds.
    pub(crate) fn canonicalize_goal(
        delegate: &'a D,
        goal: Goal<I, I::Predicate>,
        opaque_types: &[(ty::OpaqueTypeKey<I>, I::Ty)],
        typing_mode: TypingMode<I>,
    ) -> (Vec<I::GenericArg>, I::CanonicalInput) {
        let predefined_opaques_in_body = delegate.cx().mk_predefined_opaques_in_body(opaque_types);

        let mk_canonical_input = |var_kinds, goal, predefined_opaques_in_body| {
            let value = QueryInput { goal, predefined_opaques_in_body };
            debug_assert!(!value.has_infer(), "unexpected infer in {value:?}");
            debug_assert!(!value.has_placeholders(), "unexpected placeholders in {value:?}");
            delegate.cx().mk_canonical_input(ty::CanonicalQueryInput {
                canonical: Canonical { max_universe: ty::UniverseIndex::ROOT, var_kinds, value },
                typing_mode: TypingModeEqWrapper(typing_mode),
            })
        };

        if !goal.has_type_flags(NEEDS_CANONICAL)
            && !predefined_opaques_in_body.has_type_flags(NEEDS_CANONICAL)
        {
            let var_kinds = Default::default();
            return (vec![], mk_canonical_input(var_kinds, goal, predefined_opaques_in_body));
        }

        let Goal { param_env, predicate } = goal;

        let mut canonicalizer =
            Canonicalizer::new(delegate, CanonicalizeMode::Input(CanonicalizeInputKind::ParamEnv));

        // First canonicalize the `param_env` while keeping `'static`.
        //
        // For this, we first check if `param_env` even needs canonicalization. If it does, then
        // we check whether we can use the global cache for this param_env. As we only use
        // the `param_env` itself as the cache key, considering any additional information
        // during its canonicalization would be incorrect. We always canonicalize region
        // inference variables in a separate universe, so these are fine. However, we do
        // track the universe of type and const inference variables so these must not be
        // globally cached. We don't rely on any additional information when canonicalizing
        // placeholders.
        let (param_env, param_env_var_kinds) = if !param_env.has_type_flags(NEEDS_CANONICAL) {
            (param_env, None)
        } else if !param_env.has_non_region_infer() {
            delegate.cx().with_canonical_param_env_cache(|cache| match cache.0.entry(param_env) {
                Entry::Vacant(e) => {
                    // Cache miss. Do `env` canonicalization, make the interned (i.e., uniquely
                    // identified) canonicalized variable kind list so it can also be cached, and
                    // fill in the cache entry.
                    let param_env = param_env.fold_with(&mut canonicalizer);
                    let var_kinds =
                        delegate.cx().mk_canonical_var_kinds(&canonicalizer.state.var_kinds);
                    e.insert(CanonicalParamEnvCacheEntry {
                        param_env,
                        variables: canonicalizer.state.variables.clone(),
                        var_kinds,
                        variable_lookup_table: canonicalizer.state.variable_lookup_table.clone(),
                    });
                    (param_env, Some(var_kinds))
                }
                Entry::Occupied(e) => {
                    // Cache hit; no canonicalization required. Just set up `canonicalizer`.
                    let e = e.get();
                    canonicalizer.state.variables.clone_from(&e.variables);
                    e.var_kinds.as_slice().clone_into(&mut canonicalizer.state.var_kinds);
                    canonicalizer.state.variable_lookup_table.clone_from(&e.variable_lookup_table);
                    (e.param_env, Some(e.var_kinds))
                }
            })
        } else {
            // Do `env` canonicalization.
            (param_env.fold_with(&mut canonicalizer), None)
        };

        // Transform `canonicalizer` from `ParamEnv` to `Predicate` mode, resulting in a
        // canonicalizer that can canonicalize the rest of the input without keeping `'static`.
        //
        // We do not reuse the cache as it may contain entries whose canonicalized
        // value contains `'static`. While we could alternatively handle this by
        // checking for `'static` when using cached entries, this does not
        // feel worth the effort. I do not expect that a `ParamEnv` will ever
        // contain huge types that are then repeated in the predicate, so there
        // should be no missed caching of significance.
        //
        // We clear the cache rather than deleting it or replacing it with an empty cache. This
        // lets the allocated capacity be reused later.
        canonicalizer.canonicalize_mode = CanonicalizeMode::Input(CanonicalizeInputKind::Predicate);
        canonicalizer.state.cache.clear();

        let predicate = predicate.fold_with(&mut canonicalizer);
        let goal = Goal { param_env, predicate };

        let predefined_opaques_in_body =
            if predefined_opaques_in_body.has_type_flags(NEEDS_CANONICAL) {
                predefined_opaques_in_body.fold_with(&mut canonicalizer)
            } else {
                predefined_opaques_in_body
            };

        // All placeholders and vars are canonicalized in the root universe.
        debug_assert!(
            canonicalizer
                .state
                .var_kinds
                .iter()
                .all(|var| var.universe() == ty::UniverseIndex::ROOT),
            "expected all vars to be canonicalized in root universe: {:#?}",
            canonicalizer.state.var_kinds,
        );

        let variables = canonicalizer.state.variables.clone();
        let var_kinds = match param_env_var_kinds {
            Some(cached) if cached.len() == canonicalizer.state.variables.len() => {
                // We already interned the `param_env` var_kinds, and predicate canonicalization
                // didn't add any new ones, so we can reuse it.
                debug_assert_eq!(cached.as_slice(), canonicalizer.state.var_kinds.as_slice());
                cached
            }
            _ => delegate.cx().mk_canonical_var_kinds(&canonicalizer.state.var_kinds),
        };

        // We have finished with this canonicalizer and can return its state to the delegate for
        // later reuse.
        delegate.release_canonicalizer_state(canonicalizer.state);

        (variables, mk_canonical_input(var_kinds, goal, predefined_opaques_in_body))
    }

    /// Canonicalizes a query input such that all placeholder args are replaced
    /// with existential variables. `'static` regions are kept as-is.
    pub(crate) fn canonicalize_goal_existentially(
        delegate: &D,
        goal: Goal<I, I::Predicate>,
    ) -> I::CanonicalInput {
        let predefined_opaques_in_body = delegate.cx().mk_predefined_opaques_in_body(&[]);

        let mk_canonical_input = |var_kinds, goal, predefined_opaques_in_body| {
            let value = QueryInput { goal, predefined_opaques_in_body };
            debug_assert!(!value.has_infer(), "unexpected infer in {value:?}");
            debug_assert!(!value.has_placeholders(), "unexpected placeholders in {value:?}");
            delegate.cx().mk_canonical_input(ty::CanonicalQueryInput {
                canonical: Canonical { max_universe: ty::UniverseIndex::ROOT, var_kinds, value },
                typing_mode: TypingModeEqWrapper(ty::TypingMode::Coherence(
                    ty::ConsiderNewUpstreamImpls::No,
                )),
            })
        };

        // Keep literal `'static` in the predicate just as we do in the caller bounds.
        let mut canonicalizer =
            Canonicalizer::new(delegate, CanonicalizeMode::Input(CanonicalizeInputKind::ParamEnv));

        let goal = goal.fold_with(&mut canonicalizer);
        for (index, kind) in canonicalizer.state.var_kinds.iter_mut().enumerate() {
            let ui = kind.universe();
            *kind = match *kind {
                CanonicalVarKind::PlaceholderTy(_) => {
                    CanonicalVarKind::Ty { ui, sub_root: index.into() }
                }
                CanonicalVarKind::PlaceholderRegion(_) => CanonicalVarKind::Region(ui),
                CanonicalVarKind::PlaceholderConst(_) => CanonicalVarKind::Const(ui),
                kind => kind,
            };
        }

        debug_assert!(
            canonicalizer
                .state
                .var_kinds
                .iter()
                .all(|var| var.universe() == ty::UniverseIndex::ROOT),
            "expected all vars to be canonicalized in root universe: {:#?}",
            canonicalizer.state.var_kinds,
        );
        let var_kinds =
            canonicalizer.delegate.cx().mk_canonical_var_kinds(&canonicalizer.state.var_kinds);

        canonicalizer.delegate.release_canonicalizer_state(canonicalizer.state);

        mk_canonical_input(var_kinds, goal, predefined_opaques_in_body)
    }

    fn get_or_insert_bound_var(
        &mut self,
        arg: impl Into<I::GenericArg>,
        kind: CanonicalVarKind<I>,
    ) -> ty::BoundVar {
        // The exact value of 16 here doesn't matter that much (8 and 32 give extremely similar
        // results). So long as we have protection against the rare cases where the length reaches
        // 1000+ (e.g. `wg-grammar`).
        let arg = arg.into();
        let idx = if self.state.variables.len() > 16 {
            if self.state.variable_lookup_table.is_empty() {
                self.state
                    .variable_lookup_table
                    .extend(self.state.variables.iter().copied().zip(0..));
            }

            *self.state.variable_lookup_table.entry(arg).or_insert_with(|| {
                let var = self.state.variables.len();
                self.state.variables.push(arg);
                self.state.var_kinds.push(kind);
                var
            })
        } else {
            self.state.variables.iter().position(|&v| v == arg).unwrap_or_else(|| {
                let var = self.state.variables.len();
                self.state.variables.push(arg);
                self.state.var_kinds.push(kind);
                var
            })
        };

        ty::BoundVar::from(idx)
    }

    fn get_or_insert_sub_root(&mut self, vid: ty::TyVid) -> ty::BoundVar {
        let root_vid = self.delegate.sub_unification_table_root_var(vid);
        let idx = *self
            .state
            .sub_root_lookup_table
            .entry(root_vid)
            .or_insert_with(|| self.state.variables.len());
        ty::BoundVar::from(idx)
    }

    fn inner_fold_ty(&mut self, t: I::Ty) -> I::Ty {
        let kind = match t.kind() {
            ty::Infer(i) => match i {
                ty::TyVar(vid) => {
                    debug_assert_eq!(
                        self.delegate.shallow_resolve_ty_var(vid),
                        t,
                        "ty vid should have been resolved fully before canonicalization"
                    );

                    let sub_root = self.get_or_insert_sub_root(vid);
                    let ui = match self.canonicalize_mode {
                        CanonicalizeMode::Input(_) => ty::UniverseIndex::ROOT,
                        CanonicalizeMode::Response { .. } => self
                            .delegate
                            .universe_of_ty(vid)
                            .unwrap_or_else(|| panic!("ty var should have been resolved: {t:?}")),
                    };
                    CanonicalVarKind::Ty { ui, sub_root }
                }
                ty::IntVar(vid) => {
                    debug_assert_eq!(
                        self.delegate.shallow_resolve_int_var(vid),
                        t,
                        "ty vid should have been resolved fully before canonicalization"
                    );
                    CanonicalVarKind::Int
                }
                ty::FloatVar(vid) => {
                    debug_assert_eq!(
                        self.delegate.shallow_resolve_float_var(vid),
                        t,
                        "ty vid should have been resolved fully before canonicalization"
                    );
                    CanonicalVarKind::Float
                }
                ty::FreshTy(_) | ty::FreshIntTy(_) | ty::FreshFloatTy(_) => {
                    panic!("fresh vars not expected in canonicalization")
                }
            },
            ty::Placeholder(placeholder) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_ty(),
                CanonicalizeMode::Response { .. } => CanonicalVarKind::PlaceholderTy(placeholder),
            },
            ty::Param(_) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_ty(),
                CanonicalizeMode::Response { .. } => panic!("param ty in response: {t:?}"),
            },
            ty::Bool
            | ty::Char
            | ty::Int(_)
            | ty::Uint(_)
            | ty::Float(_)
            | ty::Adt(_, _)
            | ty::Foreign(_)
            | ty::Str
            | ty::Array(_, _)
            | ty::Slice(_)
            | ty::RawPtr(_, _)
            | ty::Ref(_, _, _)
            | ty::Pat(_, _)
            | ty::FnDef(_, _)
            | ty::FnPtr(..)
            | ty::UnsafeBinder(_)
            | ty::Dynamic(_, _)
            | ty::Closure(..)
            | ty::CoroutineClosure(..)
            | ty::Coroutine(_, _)
            | ty::CoroutineWitness(..)
            | ty::Never
            | ty::Tuple(_)
            | ty::Alias(_, _)
            | ty::Bound(_, _)
            | ty::Error(_) => {
                return t.super_fold_with(self);
            }

            // FIXME(scrabsha)
            ty::View(..) => unimplemented!(),
        };

        let var = self.get_or_insert_bound_var(t, kind);

        Ty::new_canonical_bound(self.cx(), var)
    }

    #[inline]
    fn new_placeholder_ty(&self) -> CanonicalVarKind<I> {
        CanonicalVarKind::PlaceholderTy(PlaceholderType::new_anon(
            ty::UniverseIndex::ROOT,
            self.state.variables.len().into(),
        ))
    }

    #[inline]
    fn new_placeholder_region(&self) -> CanonicalVarKind<I> {
        CanonicalVarKind::PlaceholderRegion(PlaceholderRegion::new_anon(
            ty::UniverseIndex::ROOT,
            self.state.variables.len().into(),
        ))
    }

    #[inline]
    fn new_placeholder_const(&self) -> CanonicalVarKind<I> {
        CanonicalVarKind::PlaceholderConst(PlaceholderConst::new_anon(
            ty::UniverseIndex::ROOT,
            self.state.variables.len().into(),
        ))
    }
}

impl<D: SolverDelegate<Interner = I>, I: Interner> TypeFolder<I> for Canonicalizer<'_, D, I> {
    fn cx(&self) -> I {
        self.delegate.cx()
    }

    fn fold_region(&mut self, r: Region<I>) -> Region<I> {
        // We canonicalize free regions from the input into placeholder regions so that
        // region constraints created in nested contexts can be propagated back to the
        // caller, instead of unifying them.
        // See the following Zulip discussion for details:
        // https://rust-lang.zulipchat.com/#narrow/channel/364551-t-types.2Ftrait-system-refactor/topic/A.20question.20on.20.23251/near/579240238
        let kind = match r.kind() {
            ty::ReBound(..) => return r,

            // We don't canonicalize `ReStatic` in the `param_env` as we use it
            // when checking whether a `ParamEnv` candidate is global.
            ty::ReStatic => match self.canonicalize_mode {
                CanonicalizeMode::Input(CanonicalizeInputKind::Predicate) => {
                    self.new_placeholder_region()
                }
                CanonicalizeMode::Input(CanonicalizeInputKind::ParamEnv)
                | CanonicalizeMode::Response { .. } => return r,
            },

            // `ReErased` should only be encountered in the hidden
            // type of an opaque for regions that are ignored for the purposes of
            // captures.
            //
            // FIXME: We should investigate the perf implications of not uniquifying
            // `ReErased`. We may be able to short-circuit registering region
            // obligations if we encounter a `ReErased` on one side, for example.
            ty::ReErased | ty::ReError(_) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_region(),
                CanonicalizeMode::Response { .. } => return r,
            },

            ty::ReEarlyParam(_) | ty::ReLateParam(_) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_region(),
                CanonicalizeMode::Response { .. } => {
                    panic!("unexpected region in response: {r:?}")
                }
            },

            ty::RePlaceholder(placeholder) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_region(),
                CanonicalizeMode::Response { max_input_universe } => {
                    // If we have a placeholder region inside of a query, it must be from
                    // a new universe, unless from the root universe, which is used for
                    // canonicalization of any free region from the input.
                    if placeholder.universe() != ty::UniverseIndex::ROOT
                        && max_input_universe.can_name(placeholder.universe())
                    {
                        panic!("new placeholder in universe {max_input_universe:?}: {r:?}");
                    }
                    CanonicalVarKind::PlaceholderRegion(placeholder)
                }
            },

            ty::ReVar(vid) => {
                debug_assert_eq!(
                    self.delegate.shallow_resolve_region_var(vid),
                    r,
                    "region vid should have been resolved fully before canonicalization"
                );
                match self.canonicalize_mode {
                    CanonicalizeMode::Input(_) => self.new_placeholder_region(),
                    CanonicalizeMode::Response { .. } => {
                        CanonicalVarKind::Region(self.delegate.universe_of_region(vid).unwrap())
                    }
                }
            }
        };

        let var = self.get_or_insert_bound_var(r, kind);

        Region::new_canonical_bound(self.cx(), var)
    }

    fn fold_ty(&mut self, t: I::Ty) -> I::Ty {
        if !t.flags().intersects(NEEDS_CANONICAL) {
            t
        } else if let Some(&ty) = self.state.cache.get(&t) {
            ty
        } else {
            let res = self.inner_fold_ty(t);
            let is_unseen = self.state.cache.insert(t, res);
            assert!(is_unseen);
            res
        }
    }

    fn fold_const(&mut self, c: Const<I>) -> Const<I> {
        if !c.flags().intersects(NEEDS_CANONICAL) {
            return c;
        }

        let kind = match c.kind() {
            ty::ConstKind::Infer(i) => match i {
                ty::InferConst::Var(vid) => {
                    debug_assert_eq!(
                        self.delegate.shallow_resolve_const_var(vid),
                        c,
                        "const vid should have been resolved fully before canonicalization"
                    );

                    match self.canonicalize_mode {
                        CanonicalizeMode::Input(_) => {
                            CanonicalVarKind::Const(ty::UniverseIndex::ROOT)
                        }
                        CanonicalizeMode::Response { .. } => {
                            CanonicalVarKind::Const(self.delegate.universe_of_const(vid).unwrap())
                        }
                    }
                }
                ty::InferConst::Fresh(_) => unimplemented!(),
            },
            ty::ConstKind::Placeholder(placeholder) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_const(),
                CanonicalizeMode::Response { .. } => {
                    CanonicalVarKind::PlaceholderConst(placeholder)
                }
            },
            ty::ConstKind::Param(_) => match self.canonicalize_mode {
                CanonicalizeMode::Input(_) => self.new_placeholder_const(),
                CanonicalizeMode::Response { .. } => panic!("param ty in response: {c:?}"),
            },
            // FIXME: See comment above -- we could fold the region separately or something.
            ty::ConstKind::Bound(_, _)
            | ty::ConstKind::Alias(_, _)
            | ty::ConstKind::Value(_)
            | ty::ConstKind::Error(_)
            | ty::ConstKind::Expr(_) => return c.super_fold_with(self),
        };

        let var = self.get_or_insert_bound_var(c, kind);

        Const::new_canonical_bound(self.cx(), var)
    }

    fn fold_predicate<P: PredicateProxy<I>>(&mut self, p: P) -> P {
        if !p.flags().intersects(NEEDS_CANONICAL) { p } else { p.super_fold_with(self) }
    }

    fn fold_clauses(&mut self, c: I::Clauses) -> I::Clauses {
        match self.canonicalize_mode {
            CanonicalizeMode::Input(CanonicalizeInputKind::ParamEnv)
            | CanonicalizeMode::Response { max_input_universe: _ } => {}
            CanonicalizeMode::Input(CanonicalizeInputKind::Predicate) => {
                panic!("erasing 'static in env")
            }
        }
        if !c.flags().intersects(NEEDS_CANONICAL) { c } else { c.super_fold_with(self) }
    }
}
