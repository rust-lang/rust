use derive_where::derive_where;

use super::{AvailableDepth, Cx, EvaluationResult, InputId, NestedGoals, RequiredDepth};
use crate::data_structures::{HashMap, IndexSet};

#[derive_where(Default; X: Cx)]
pub(super) struct InputIds<X: Cx> {
    inputs: IndexSet<X::Input>,
}

impl<X: Cx> InputIds<X> {
    const fn new() -> Self {
        InputIds { inputs: IndexSet::with_hasher(rustc_hash::FxBuildHasher) }
    }

    pub(super) fn get_or_assign(&mut self, input: X::Input) -> InputId {
        let (index, _) = self.inputs.insert_full(input);
        InputId::from_usize(index)
    }

    pub(super) fn get(&self, input: X::Input) -> Option<InputId> {
        self.inputs.get_index_of(&input).map(InputId::from_usize)
    }

    pub(super) fn input(&self, id: InputId) -> X::Input {
        self.inputs[id.as_usize()]
    }
}

struct Success<X: Cx> {
    required_depth: RequiredDepth,
    nested_goals: NestedGoals,
    result: X::Tracked<X::Result>,
}

struct WithOverflow<X: Cx> {
    nested_goals: NestedGoals,
    result: X::Tracked<X::Result>,
}

/// The cache entry for a given input.
///
/// This contains results whose computation never hit the
/// recursion limit in `success`, and all results which hit
/// the recursion limit in `with_overflow`.
#[derive_where(Default; X: Cx)]
struct CacheEntry<X: Cx> {
    success: Option<Success<X>>,
    with_overflow: HashMap<RequiredDepth, WithOverflow<X>>,
}

#[derive_where(Debug; X: Cx)]
pub(super) struct CacheData<'a, X: Cx> {
    pub(super) result: X::Result,
    pub(super) required_depth: RequiredDepth,
    pub(super) encountered_overflow: bool,
    pub(super) nested_goals: &'a NestedGoals,
}

#[derive_where(Default; X: Cx)]
pub(super) struct CacheEntries<X: Cx> {
    map: HashMap<X::Input, CacheEntry<X>>,
}

impl<X: Cx> CacheEntries<X> {
    const fn new() -> Self {
        CacheEntries { map: HashMap::with_hasher(rustc_hash::FxBuildHasher) }
    }

    /// Insert a final result into the global cache.
    pub(super) fn insert(
        &mut self,
        cx: X,
        input: X::Input,
        evaluation_result: EvaluationResult<X>,
        dep_node: X::DepNodeIndex,
    ) {
        let EvaluationResult {
            encountered_overflow,
            required_depth,
            heads,
            mut nested_goals,
            result,
        } = evaluation_result;
        debug_assert!(heads.is_empty());
        nested_goals.shrink_to_fit();
        let result = cx.mk_tracked(result, dep_node);
        let entry = self.map.entry(input).or_default();
        if encountered_overflow {
            let with_overflow = WithOverflow { nested_goals, result };
            let prev = entry.with_overflow.insert(required_depth, with_overflow);
            if let Some(prev) = &prev {
                cx.assert_evaluation_is_concurrent();
                assert_eq!(cx.get_tracked(&prev.result), evaluation_result.result);
            }
        } else {
            let prev = entry.success.replace(Success { required_depth, nested_goals, result });
            if let Some(prev) = &prev {
                cx.assert_evaluation_is_concurrent();
                assert_eq!(cx.get_tracked(&prev.result), evaluation_result.result, "{input:?}");
            }
        }
    }

    /// Try to fetch a cached result, checking the recursion limit
    /// and handling root goals of coinductive cycles.
    ///
    /// If this returns `Some` the cache result can be used.
    pub(super) fn get<'a>(
        &'a self,
        cx: X,
        input: X::Input,
        available_depth: AvailableDepth,
        mut candidate_is_applicable: impl FnMut(&NestedGoals) -> bool,
    ) -> Option<CacheData<'a, X>> {
        let entry = self.map.get(&input)?;
        if let Some(Success { required_depth, ref nested_goals, ref result }) = entry.success
            && available_depth.cache_entry_is_applicable(required_depth)
            && candidate_is_applicable(nested_goals)
        {
            return Some(CacheData {
                result: cx.get_tracked(&result),
                required_depth,
                encountered_overflow: false,
                nested_goals,
            });
        }

        let additional_depth = RequiredDepth(available_depth.0);
        if let Some(WithOverflow { nested_goals, result }) =
            entry.with_overflow.get(&additional_depth)
            && candidate_is_applicable(nested_goals)
        {
            return Some(CacheData {
                result: cx.get_tracked(result),
                required_depth: additional_depth,
                encountered_overflow: true,
                nested_goals,
            });
        }

        None
    }
}

#[derive_where(Default; X: Cx)]
pub struct GlobalCache<X: Cx> {
    pub(super) entries: CacheEntries<X>,
    pub(super) input_ids: InputIds<X>,
}

impl<X: Cx> GlobalCache<X> {
    #[inline]
    pub const fn new() -> Self {
        GlobalCache { entries: CacheEntries::new(), input_ids: InputIds::new() }
    }
}
