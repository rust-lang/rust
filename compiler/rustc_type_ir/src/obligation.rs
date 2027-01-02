use std::hash::{Hash, Hasher};
use std::{cmp, fmt};

use derive_where::derive_where;
use rustc_type_ir_macros::{GenericTypeVisitable, TypeFoldable_Generic, TypeVisitable_Generic};

use crate::inherent::*;
use crate::solve::Goal;
use crate::{Interner, Upcast};

/// An obligation represents a predicate that must be proven in a
/// particular parameter environment.
#[derive_where(Clone; I: Interner, T)]
#[derive(TypeVisitable_Generic, TypeFoldable_Generic, GenericTypeVisitable)]
pub struct Obligation<I: Interner, T> {
    /// The reason this predicate must be proven.
    /// FIXME: we shouldn't ignore the cause but instead change the affected visitors
    /// to only visit predicates manually.
    #[type_foldable(identity)]
    #[type_visitable(ignore)]
    pub cause: I::ObligationCause,

    /// The environment in which the predicate must be proven.
    pub param_env: I::ParamEnv,

    /// The predicate being proven.
    pub predicate: T,

    /// The depth of this obligation in the recursive proof tree.
    #[type_foldable(identity)]
    #[type_visitable(ignore)]
    pub recursion_depth: usize,
}

impl<I: Interner, T> Obligation<I, T> {
    pub fn new(
        interner: I,
        cause: I::ObligationCause,
        param_env: I::ParamEnv,
        predicate: impl Upcast<I, T>,
    ) -> Self {
        Self::with_depth(interner, cause, 0, param_env, predicate)
    }

    pub fn with_depth(
        interner: I,
        cause: I::ObligationCause,
        recursion_depth: usize,
        param_env: I::ParamEnv,
        predicate: impl Upcast<I, T>,
    ) -> Self {
        Self { cause, param_env, predicate: predicate.upcast(interner), recursion_depth }
    }

    /// Updates the depth to be at least one greater than the parent.
    pub fn set_depth_from_parent(&mut self, parent_depth: usize) {
        self.recursion_depth = cmp::max(parent_depth + 1, self.recursion_depth);
    }
}

impl<I: Interner, T> Obligation<I, T> {
    pub fn with<P>(&self, interner: I, value: impl Upcast<I, P>) -> Obligation<I, P> {
        Obligation::with_depth(
            interner,
            self.cause.clone(),
            self.recursion_depth,
            self.param_env,
            value,
        )
    }
}

impl<I: Interner, T: Copy> Obligation<I, T> {
    pub fn as_goal(&self) -> Goal<I, T> {
        Goal { param_env: self.param_env, predicate: self.predicate }
    }
}

impl<I: Interner, T: PartialEq> PartialEq for Obligation<I, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Cause and recursion depth intentionally do not participate in
        // equality. This is important for trait-system performance.
        self.param_env == other.param_env && self.predicate == other.predicate
    }
}

impl<I: Interner, T: Eq> Eq for Obligation<I, T> {}

impl<I: Interner, T: Hash> Hash for Obligation<I, T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.param_env.hash(state);
        self.predicate.hash(state);
    }
}

impl<I: Interner, T> Obligation<I, T> {
    pub fn misc(
        interner: I,
        span: I::Span,
        body_def_id: I::LocalDefId,
        param_env: I::ParamEnv,
        predicate: impl Upcast<I, T>,
    ) -> Self {
        Self::new(interner, I::ObligationCause::misc(span, body_def_id), param_env, predicate)
    }
}

impl<I: Interner, T: fmt::Debug> fmt::Debug for Obligation<I, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if I::ObligationCause::debug_with_internals() {
            write!(
                f,
                "Obligation(predicate={:?}, cause={:?}, param_env={:?}, depth={})",
                self.predicate, self.cause, self.param_env, self.recursion_depth
            )
        } else {
            write!(f, "Obligation(predicate={:?}, depth={})", self.predicate, self.recursion_depth)
        }
    }
}

impl<I: Interner> Obligation<I, crate::Predicate<I>> {
    pub fn flip_polarity(&self, interner: I) -> Option<Self> {
        Some(Self {
            cause: self.cause.clone(),
            param_env: self.param_env,
            predicate: self.predicate.flip_polarity(interner)?,
            recursion_depth: self.recursion_depth,
        })
    }
}

impl<I: Interner> Obligation<I, crate::Binder<I, crate::TraitClause<I>>> {
    pub fn polarity(&self) -> crate::ClausePolarity {
        self.predicate.skip_binder().polarity
    }

    pub fn self_ty(&self) -> crate::Binder<I, I::Ty> {
        self.predicate.map_bound(|p| p.self_ty())
    }
}
