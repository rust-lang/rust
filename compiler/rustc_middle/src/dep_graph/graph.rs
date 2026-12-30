use std::assert_matches;
use std::cell::Cell;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use rustc_data_structures::fingerprint::{Fingerprint, PackedFingerprint};
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::profiling::{QueryInvocationId, SelfProfilerRef};
use rustc_data_structures::sharded::ShardedHashMap;
use rustc_data_structures::stable_hash::{StableHash, StableHasher};
use rustc_data_structures::sync::{AtomicU64, Lock, WorkerLocal};
use rustc_data_structures::unord::UnordMap;
use rustc_errors::DiagInner;
use rustc_hir::def::DefKind;
use rustc_index::IndexVec;
use rustc_macros::{Decodable, Encodable};
use rustc_serialize::opaque::{FileEncodeResult, FileEncoder};
use rustc_session::Session;
use rustc_span::Symbol;
use smallvec::SmallVec;
use tracing::instrument;
#[cfg(debug_assertions)]
use {super::debug::EdgeFilter, std::env};

use super::edges::{ReadsRecorder, SMALL_READS_MAX, TaskReads};
use super::retained::RetainedDepGraph;
use super::serialized::{GraphEncoder, SerializedDepGraph, SerializedDepNodeIndex};
use super::store::{DepGraphStore, StoreConfig, diff_sorted};
use super::{DepKind, DepNode, WorkProductId, read_deps, with_deps};
use crate::ich::StableHashState;
use crate::ty::TyCtxt;
use crate::verify_ich::incremental_verify_ich;

/// Tracks 'side effects' for a particular query.
/// This struct is saved to disk along with the query result,
/// and loaded from disk if we mark the query as green.
/// This allows us to 'replay' changes to global state
/// that would otherwise only occur if we actually
/// executed the query method.
///
/// Each side effect gets an unique dep node index which is added
/// as a dependency of the query which had the effect.
#[derive(Debug, Encodable, Decodable)]
pub enum QuerySideEffect {
    /// Stores a diagnostic emitted during query execution.
    /// This diagnostic will be re-emitted if we mark
    /// the query as green, as that query will have the side
    /// effect dep node as a dependency.
    Diagnostic(DiagInner),
    /// Records the feature used during query execution.
    /// This feature will be inserted into `query_system.used_features`
    /// if we mark the query as green, as that query will have
    /// the side effect dep node as a dependency.
    CheckFeature { symbol: Symbol },
}

pub struct DepGraph {
    prof: SelfProfilerRef,

    data: Option<Arc<DepGraphData>>,

    /// This field is used for assigning DepNodeIndices when running in
    /// non-incremental mode. Even in non-incremental mode we make sure that
    /// each task has a `DepNodeIndex` that uniquely identifies it. This unique
    /// ID is used for self-profiling.
    virtual_dep_node_index: Arc<AtomicU32>,
}

impl Drop for DepGraph {
    fn drop(&mut self) {
        let data = self.data.take();
        self.prof.generic_activity("drop_dep_graph").run(move || drop(data));
    }
}

rustc_index::newtype_index! {
    pub struct DepNodeIndex {}
}

// We store a large collection of these in `prev_index_to_index` during
// non-full incremental builds, and want to ensure that the element size
// doesn't inadvertently increase.
rustc_data_structures::static_assert_size!(Option<DepNodeIndex>, 4);

impl DepNodeIndex {
    const SINGLETON_ZERO_DEPS_ANON_NODE: DepNodeIndex = DepNodeIndex::ZERO;
    pub const FOREVER_RED_NODE: DepNodeIndex = DepNodeIndex::from_u32(1);
}

impl From<DepNodeIndex> for QueryInvocationId {
    #[inline(always)]
    fn from(dep_node_index: DepNodeIndex) -> Self {
        QueryInvocationId(dep_node_index.as_u32())
    }
}

pub(crate) struct MarkFrame<'a> {
    index: SerializedDepNodeIndex,
    parent: Option<&'a MarkFrame<'a>>,
}

/// The edge list of one node being marked green: it occupies `buf[start..]` of the shared
/// scratch buffer and is popped again on drop, restoring the buffer for the enclosing call.
struct EdgeFrame<'a> {
    buf: &'a mut Vec<DepNodeIndex>,
    start: usize,
}

impl<'a> EdgeFrame<'a> {
    #[inline]
    fn new(buf: &'a mut Vec<DepNodeIndex>) -> Self {
        EdgeFrame { start: buf.len(), buf }
    }

    #[inline]
    fn push(&mut self, edge: DepNodeIndex) {
        self.buf.push(edge);
    }

    /// The edges pushed onto this frame so far.
    #[inline]
    fn get(&self) -> &[DepNodeIndex] {
        &self.buf[self.start..]
    }
}

impl Drop for EdgeFrame<'_> {
    #[inline]
    fn drop(&mut self) {
        self.buf.truncate(self.start);
    }
}

#[derive(Debug)]
pub enum DepNodeColor {
    Green(DepNodeIndex),
    Red,
    Unknown,
}

pub struct DepGraphData {
    /// The new encoding of the dependency graph, optimized for red/green
    /// tracking. The `current` field is the dependency graph of only the
    /// current compilation session: We don't merge the previous dep-graph into
    /// current one anymore, but we do reference shared data to save space.
    current: CurrentDepGraph,

    /// The dep-graph from the previous compilation session. It contains all
    /// nodes and edges as well as all fingerprints of nodes that have them.
    previous: Arc<SerializedDepGraph>,

    colors: DepNodeColorMap,

    /// When we load, there may be `.o` files, cached MIR, or other such
    /// things available to us. If we find that they are not dirty, we
    /// load the path to the file storing those work-products here into
    /// this map. We can later look for and extract that data.
    previous_work_products: WorkProductMap,

    /// Used by incremental compilation tests to assert that
    /// a particular query result was decoded from disk
    /// (not just marked green)
    debug_loaded_from_disk: Lock<FxHashSet<DepNode>>,

    /// Per-worker edge buffer amortized across `try_mark_green` calls.
    green_edge_buf: WorkerLocal<Cell<Vec<DepNodeIndex>>>,

    /// Pool of read recorders, amortized across tasks. Global rather than per worker so the
    /// retained memory is bounded by the total number of concurrently recording tasks.
    read_recorder_pool: Lock<Vec<ReadsRecorder>>,

    /// Experimental push mode (`-Zincremental-push-dep-graph`): set once red has been propagated
    /// forward from the changed inputs. See [`DepGraph::push_propagate`].
    push: OnceLock<PushState>,

    /// Replaces `PushState::suspect` once red has been propagated a second time, see
    /// [`DepGraph::push_refine`].
    refined: OnceLock<Suspects>,

    /// Replaces `refined` once red has been propagated before codegen, see
    /// [`DepGraph::push_refine_codegen`].
    codegen_refined: OnceLock<Suspects>,

    /// Delta mode: previous-session nodes dropped by [`DepGraph::push_finish`].
    delta_dropped: OnceLock<FxHashSet<u32>>,
}

/// Result of [`DepGraph::push_propagate`].
struct PushState {
    suspects: Suspects,
    /// The nodes that were red before the propagation started.
    red: Vec<u32>,
    /// Previous-session nodes that depend on a `SideEffect` node, directly or not. The side effects
    /// must be replayed when the node is marked green.
    reaches_side_effect: Vec<bool>,
}

/// Previous-session nodes that may have changed: reachable from a red node, or from an input that
/// was not executed yet, without being proven green by re-execution. Every other previous-session
/// node is green by construction.
struct Suspects {
    is_suspect: Vec<bool>,
    /// The indices set in `is_suspect`.
    list: Vec<u32>,
}

/// Experimental push mode for incremental compilation, enabled with `-Zincremental-push-dep-graph`.
pub(crate) fn push_dg_enabled() -> bool {
    rustc_data_structures::incr_experiments::push_dep_graph()
}

/// Prints when parts of the work start and end (`-Zincremental-phases`), in order to assign the
/// samples of a profile to them.
pub struct Phases(Option<std::time::Instant>);

impl Phases {
    pub fn start() -> Self {
        Phases(rustc_data_structures::incr_experiments::phases().then(std::time::Instant::now))
    }

    /// Ends the current part and starts the next one.
    pub fn done(&mut self, name: &str) {
        if let Some(start) = &mut self.0 {
            let end = std::time::Instant::now();
            eprintln!("PHASE {name} | {start:?} | {end:?}");
            *start = std::time::Instant::now();
        }
    }
}

fn push_stats_enabled() -> bool {
    rustc_data_structures::incr_experiments::stats()
}

pub fn hash_result<R>(hcx: &mut StableHashState<'_>, result: &R) -> Fingerprint
where
    R: StableHash,
{
    let mut stable_hasher = StableHasher::new();
    result.stable_hash(hcx, &mut stable_hasher);
    stable_hasher.finish()
}

impl DepGraph {
    pub fn new(
        session: &Session,
        prev_graph: Arc<SerializedDepGraph>,
        prev_work_products: WorkProductMap,
        encoder: FileEncoder,
        store_config: Option<StoreConfig>,
    ) -> DepGraph {
        let prev_index_space_len = prev_graph.index_space_len();

        let current = CurrentDepGraph::new(
            session,
            prev_index_space_len,
            encoder,
            Arc::clone(&prev_graph),
            store_config,
        );

        let colors = DepNodeColorMap::new(prev_index_space_len);

        if current.encoder.identity() {
            // Push mode: previous-session nodes keep their index, including the two reserved
            // nodes, which are re-created at their fixed indices.
            current.encoder.send_new_at(
                DepNodeIndex::SINGLETON_ZERO_DEPS_ANON_NODE,
                DepNode {
                    kind: DepKind::AnonZeroDeps,
                    key_fingerprint: current.anon_id_seed.into(),
                },
                Fingerprint::ZERO,
                &[],
            );
            current.encoder.send_new_at(
                DepNodeIndex::FOREVER_RED_NODE,
                DepNode { kind: DepKind::Red, key_fingerprint: Fingerprint::ZERO.into() },
                Fingerprint::ZERO,
                &[],
            );
            let zero = SerializedDepNodeIndex::from_u32(0);
            let result = colors.try_set_color(
                zero,
                DesiredColor::Green { index: DepNodeIndex::SINGLETON_ZERO_DEPS_ANON_NODE },
            );
            assert_matches!(result, TrySetColorResult::Success);
            let result =
                colors.try_set_color(SerializedDepNodeIndex::from_u32(1), DesiredColor::Red);
            assert_matches!(result, TrySetColorResult::Success);
            return DepGraph {
                prof: session.prof.clone(),
                data: Some(Arc::new(DepGraphData {
                    previous_work_products: prev_work_products,
                    current,
                    previous: prev_graph,
                    colors,
                    debug_loaded_from_disk: Default::default(),
                    green_edge_buf: WorkerLocal::default(),
                    read_recorder_pool: Lock::new(Vec::new()),
                    push: OnceLock::new(),
                    refined: OnceLock::new(),
                    codegen_refined: OnceLock::new(),
                    delta_dropped: OnceLock::new(),
                })),
                virtual_dep_node_index: Arc::new(AtomicU32::new(0)),
            };
        }

        // Instantiate a node with zero dependencies only once for anonymous queries.
        let _green_node_index = current.alloc_new_node(
            DepNode { kind: DepKind::AnonZeroDeps, key_fingerprint: current.anon_id_seed.into() },
            &[],
            Fingerprint::ZERO,
        );
        assert_eq!(_green_node_index, DepNodeIndex::SINGLETON_ZERO_DEPS_ANON_NODE);

        // Create a single always-red node, with no dependencies of its own.
        // Other nodes can use the always-red node as a fake dependency, to
        // ensure that their dependency list will never be all-green.
        let red_node_index = current.alloc_new_node(
            DepNode { kind: DepKind::Red, key_fingerprint: Fingerprint::ZERO.into() },
            &[],
            Fingerprint::ZERO,
        );
        assert_eq!(red_node_index, DepNodeIndex::FOREVER_RED_NODE);
        if prev_index_space_len > 0 {
            let prev_index =
                const { SerializedDepNodeIndex::from_u32(DepNodeIndex::FOREVER_RED_NODE.as_u32()) };
            let result = colors.try_set_color(prev_index, DesiredColor::Red);
            assert_matches!(result, TrySetColorResult::Success);
        }

        DepGraph {
            prof: session.prof.clone(),
            data: Some(Arc::new(DepGraphData {
                previous_work_products: prev_work_products,
                current,
                previous: prev_graph,
                colors,
                debug_loaded_from_disk: Default::default(),
                green_edge_buf: WorkerLocal::default(),
                read_recorder_pool: Lock::new(Vec::new()),
                push: OnceLock::new(),
                refined: OnceLock::new(),
                codegen_refined: OnceLock::new(),
                delta_dropped: OnceLock::new(),
            })),
            virtual_dep_node_index: Arc::new(AtomicU32::new(0)),
        }
    }

    pub fn new_disabled(sess: &Session) -> DepGraph {
        DepGraph {
            prof: sess.prof.clone(),
            data: None,
            virtual_dep_node_index: Arc::new(AtomicU32::new(0)),
        }
    }

    #[inline]
    pub fn data(&self) -> Option<&DepGraphData> {
        self.data.as_deref()
    }

    /// Returns `true` if we are actually building the full dep-graph, and `false` otherwise.
    #[inline]
    pub fn is_fully_enabled(&self) -> bool {
        self.data.is_some()
    }

    /// Returns a clone of the in-memory retained dep graph, if it is being built
    /// (i.e. `-Zquery-dep-graph` is set). Cloning rather than exposing the lock keeps
    /// callers from holding it while forcing queries, which would deadlock against a
    /// reentrant `record` under the parallel frontend.
    pub fn retained_dep_graph(&self) -> Option<RetainedDepGraph> {
        self.data.as_ref().and_then(|data| data.current.encoder.retained_dep_graph())
    }

    pub fn assert_ignored(&self) {
        if let Some(..) = self.data {
            read_deps(|task_deps| {
                assert_matches!(
                    task_deps,
                    TaskDepsRef::Ignore,
                    "expected no task dependency tracking"
                );
            })
        }
    }

    pub fn assert_eval_always(&self) {
        if self.data.is_some() {
            read_deps(|deps| {
                assert_matches!(deps, TaskDepsRef::EvalAlways, "expected eval always context")
            });
        }
    }

    pub fn with_ignore<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R,
    {
        with_deps(TaskDepsRef::Ignore, op)
    }

    /// Used to wrap the deserialization of a query result from disk,
    /// This method enforces that no new `DepNodes` are created during
    /// query result deserialization.
    ///
    /// Enforcing this makes the query dep graph simpler - all nodes
    /// must be created during the query execution, and should be
    /// created from inside the 'body' of a query (the implementation
    /// provided by a particular compiler crate).
    ///
    /// Consider the case of three queries `A`, `B`, and `C`, where
    /// `A` invokes `B` and `B` invokes `C`:
    ///
    /// `A -> B -> C`
    ///
    /// Suppose that decoding the result of query `B` required re-computing
    /// the query `C`. If we did not create a fresh `TaskDeps` when
    /// decoding `B`, we would still be using the `TaskDeps` for query `A`
    /// (if we needed to re-execute `A`). This would cause us to create
    /// a new edge `A -> C`. If this edge did not previously
    /// exist in the `DepGraph`, then we could end up with a different
    /// `DepGraph` at the end of compilation, even if there were no
    /// meaningful changes to the overall program (e.g. a newline was added).
    /// In addition, this edge might cause a subsequent compilation run
    /// to try to force `C` before marking other necessary nodes green. If
    /// `C` did not exist in the new compilation session, then we could
    /// get an ICE. Normally, we would have tried (and failed) to mark
    /// some other query green (e.g. `item_children`) which was used
    /// to obtain `C`, which would prevent us from ever trying to force
    /// a nonexistent `D`.
    ///
    /// It might be possible to enforce that all `DepNode`s read during
    /// deserialization already exist in the previous `DepGraph`. In
    /// the above example, we would invoke `D` during the deserialization
    /// of `B`. Since we correctly create a new `TaskDeps` from the decoding
    /// of `B`, this would result in an edge `B -> D`. If that edge already
    /// existed (with the same `DepPathHash`es), then it should be correct
    /// to allow the invocation of the query to proceed during deserialization
    /// of a query result. We would merely assert that the dep-graph fragment
    /// that would have been added by invoking `C` while decoding `B`
    /// is equivalent to the dep-graph fragment that we already instantiated for B
    /// (at the point where we successfully marked B as green).
    ///
    /// However, this would require additional complexity
    /// in the query infrastructure, and is not currently needed by the
    /// decoding of any query results. Should the need arise in the future,
    /// we should consider extending the query system with this functionality.
    pub fn with_query_deserialization<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R,
    {
        with_deps(TaskDepsRef::Forbid, op)
    }

    #[inline(always)]
    pub fn with_task<'tcx, OP, R>(
        &self,
        dep_node: DepNode,
        tcx: TyCtxt<'tcx>,
        op: OP,
        hash_result: Option<fn(&mut StableHashState<'_>, &R) -> Fingerprint>,
    ) -> (R, DepNodeIndex)
    where
        OP: FnOnce() -> R,
    {
        match self.data() {
            Some(data) => data.with_task(dep_node, tcx, op, hash_result),
            None => (op(), self.next_virtual_depnode_index()),
        }
    }

    pub fn with_anon_task<'tcx, OP, R>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_kind: DepKind,
        op: OP,
    ) -> (R, DepNodeIndex)
    where
        OP: FnOnce() -> R,
    {
        match self.data() {
            Some(data) => {
                let (result, index) = data.with_anon_task_inner(tcx, dep_kind, op);
                self.read_index(index);
                (result, index)
            }
            None => (op(), self.next_virtual_depnode_index()),
        }
    }
}

impl DepGraphData {
    #[inline(always)]
    pub fn with_task<'tcx, OP, R>(
        &self,
        dep_node: DepNode,
        tcx: TyCtxt<'tcx>,
        op: OP,
        hash_result: Option<fn(&mut StableHashState<'_>, &R) -> Fingerprint>,
    ) -> (R, DepNodeIndex)
    where
        OP: FnOnce() -> R,
    {
        // If the following assertion triggers, it can have two reasons:
        // 1. Something is wrong with DepNode creation, either here or
        //    in `DepGraph::try_mark_green()`.
        // 2. Two distinct query keys get mapped to the same `DepNode`
        //    (see for example #48923).
        self.assert_dep_node_not_yet_allocated_in_current_session(tcx.sess, &dep_node, || {
            format!("forcing query with already existing `DepNode`: {dep_node:?}")
        });

        let (result, task_deps) = if tcx.is_eval_always(dep_node.kind) {
            (with_deps(TaskDepsRef::EvalAlways, op), None)
        } else {
            let task_deps = Lock::new(TaskDeps::new(
                #[cfg(debug_assertions)]
                Some(dep_node),
            ));
            (with_deps(TaskDepsRef::Allow(&task_deps), op), Some(task_deps.into_inner()))
        };

        let edges: &[DepNodeIndex] = task_deps.as_ref().map_or(&[], |deps| deps.edges());
        let mut phases = (dep_node.kind == DepKind::Metadata).then(Phases::start);
        let dep_node_index =
            self.hash_result_and_alloc_node(tcx, dep_node, edges, &result, hash_result);
        if let Some(phases) = &mut phases {
            phases.done("dependency list: write the node");
            if push_stats_enabled() {
                eprintln!("PUSH-DG metadata node: {} edges", edges.len());
            }
        }
        if let Some(TaskDeps { reads: TaskReads::Recorded(recorder), .. }) = task_deps {
            recorder.release(&self.read_recorder_pool);
        }

        (result, dep_node_index)
    }

    /// Executes something within an "anonymous" task, that is, a task the
    /// `DepNode` of which is determined by the list of inputs it read from.
    ///
    /// NOTE: this does not actually count as a read of the DepNode here.
    /// Using the result of this task without reading the DepNode will result
    /// in untracked dependencies which may lead to ICEs as nodes are
    /// incorrectly marked green.
    ///
    /// FIXME: This could perhaps return a `WithDepNode` to ensure that the
    /// user of this function actually performs the read.
    fn with_anon_task_inner<'tcx, OP, R>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_kind: DepKind,
        op: OP,
    ) -> (R, DepNodeIndex)
    where
        OP: FnOnce() -> R,
    {
        debug_assert!(!tcx.is_eval_always(dep_kind));

        let task_deps = Lock::new(TaskDeps::new(
            #[cfg(debug_assertions)]
            None,
        ));
        let result = with_deps(TaskDepsRef::Allow(&task_deps), op);
        let task_deps = task_deps.into_inner();
        let reads = task_deps.edges();

        let dep_node_index = match reads.len() {
            0 => {
                // Because the dep-node id of anon nodes is computed from the sets of its
                // dependencies we already know what the ID of this dependency-less node is
                // going to be (i.e. equal to the precomputed
                // `SINGLETON_DEPENDENCYLESS_ANON_NODE`). As a consequence we can skip creating
                // a `StableHasher` and sending the node through interning.
                DepNodeIndex::SINGLETON_ZERO_DEPS_ANON_NODE
            }
            1 => {
                // When there is only one dependency, don't bother creating a node.
                reads[0]
            }
            _ => {
                // The dep node indices are hashed here instead of hashing the dep nodes of the
                // dependencies. These indices may refer to different nodes per session, but this
                // isn't a problem here because we that ensure the final dep node hash is per
                // session only by combining it with the per session `anon_id_seed`. This hash only
                // need to map the dependencies to a single value on a per session basis.
                let mut hasher = StableHasher::new();
                reads.hash(&mut hasher);

                let target_dep_node = DepNode {
                    kind: dep_kind,
                    // Fingerprint::combine() is faster than sending Fingerprint
                    // through the StableHasher (at least as long as StableHasher
                    // is so slow).
                    key_fingerprint: self.current.anon_id_seed.combine(hasher.finish()).into(),
                };

                // The DepNodes generated by the process above are not unique. 2 queries could
                // have exactly the same dependencies. However, deserialization does not handle
                // duplicated nodes, so we do the deduplication here directly.
                //
                // As anonymous nodes are a small quantity compared to the full dep-graph, the
                // memory impact of this `anon_node_to_index` map remains tolerable, and helps
                // us avoid useless growth of the graph with almost-equivalent nodes.
                self.current.anon_node_to_index.get_or_insert_with(target_dep_node, || {
                    self.current.alloc_new_node(target_dep_node, reads, Fingerprint::ZERO)
                })
            }
        };

        if let TaskReads::Recorded(recorder) = task_deps.reads {
            recorder.release(&self.read_recorder_pool);
        }

        (result, dep_node_index)
    }

    /// Intern the new `DepNode` with the dependencies up-to-now.
    fn hash_result_and_alloc_node<'tcx, R>(
        &self,
        tcx: TyCtxt<'tcx>,
        node: DepNode,
        edges: &[DepNodeIndex],
        result: &R,
        hash_result: Option<fn(&mut StableHashState<'_>, &R) -> Fingerprint>,
    ) -> DepNodeIndex {
        let hashing_timer = tcx.prof.incr_result_hashing();
        let current_fingerprint = hash_result.map(|hash_result| {
            tcx.with_stable_hashing_context(|mut hcx| hash_result(&mut hcx, result))
        });
        let dep_node_index = self.alloc_and_color_node(node, edges, current_fingerprint);
        hashing_timer.finish_with_query_invocation_id(dep_node_index.into());
        dep_node_index
    }
}

/// Experiment: `-Zincremental-red-cause` prints why a previous node could not be marked green.
fn red_cause_enabled() -> bool {
    rustc_data_structures::incr_experiments::red_cause()
}

impl DepGraph {
    #[inline]
    pub fn read_index(&self, dep_node_index: DepNodeIndex) {
        if let Some(ref data) = self.data {
            read_deps(|task_deps| {
                let mut task_deps = match task_deps {
                    TaskDepsRef::Allow(deps) => deps.lock(),
                    TaskDepsRef::EvalAlways => {
                        // We don't need to record dependencies of eval_always
                        // queries. They are re-evaluated unconditionally anyway.
                        return;
                    }
                    TaskDepsRef::Ignore => return,
                    TaskDepsRef::Forbid => {
                        // Reading is forbidden in this context. ICE with a useful error message.
                        panic_on_forbidden_read(data, dep_node_index)
                    }
                };
                let task_deps = &mut *task_deps;

                if cfg!(debug_assertions) {
                    data.current.total_read_count.fetch_add(1, Ordering::Relaxed);
                }

                let new_read = task_deps.reads.insert(dep_node_index, &data.read_recorder_pool);
                if new_read {
                    #[cfg(debug_assertions)]
                    {
                        if let Some(target) = task_deps.node
                            && let Some(ref forbidden_edge) = data.current.forbidden_edge
                        {
                            let src = forbidden_edge.index_to_node.lock()[&dep_node_index];
                            if forbidden_edge.test(&src, &target) {
                                panic!("forbidden edge {:?} -> {:?} created", src, target)
                            }
                        }
                    }
                } else if cfg!(debug_assertions) {
                    data.current.total_duplicate_read_count.fetch_add(1, Ordering::Relaxed);
                }
            })
        }
    }

    /// This encodes a side effect by creating a node with an unique index and associating
    /// it with the node, for use in the next session.
    #[inline]
    pub fn record_diagnostic<'tcx>(&self, tcx: TyCtxt<'tcx>, diagnostic: &DiagInner) {
        if let Some(ref data) = self.data {
            read_deps(|task_deps| match task_deps {
                TaskDepsRef::EvalAlways | TaskDepsRef::Ignore => return,
                TaskDepsRef::Forbid | TaskDepsRef::Allow(..) => {
                    let dep_node_index = data
                        .encode_side_effect(tcx, QuerySideEffect::Diagnostic(diagnostic.clone()));
                    self.read_index(dep_node_index);
                }
            })
        }
    }
    /// This forces a side effect node green by running its side effect. `prev_index` would
    /// refer to a node created used `encode_side_effect` in the previous session.
    #[inline]
    pub fn force_side_effect<'tcx>(&self, tcx: TyCtxt<'tcx>, prev_index: SerializedDepNodeIndex) {
        if let Some(ref data) = self.data {
            data.force_side_effect(tcx, prev_index);
        }
    }

    #[inline]
    pub fn encode_side_effect<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        side_effect: QuerySideEffect,
    ) -> DepNodeIndex {
        if let Some(ref data) = self.data {
            data.encode_side_effect(tcx, side_effect)
        } else {
            self.next_virtual_depnode_index()
        }
    }

    /// Create a node when we force-feed a value into the query cache.
    /// This is used to remove cycles during type-checking const generic parameters.
    ///
    /// As usual in the query system, we consider the current state of the calling query
    /// only depends on the list of dependencies up to now. As a consequence, the value
    /// that this query gives us can only depend on those dependencies too. Therefore,
    /// it is sound to use the current dependency set for the created node.
    ///
    /// During replay, the order of the nodes is relevant in the dependency graph.
    /// So the unchanged replay will mark the caller query before trying to mark this one.
    /// If there is a change to report, the caller query will be re-executed before this one.
    ///
    /// FIXME: If the code is changed enough for this node to be marked before requiring the
    /// caller's node, we suppose that those changes will be enough to mark this node red and
    /// force a recomputation using the "normal" way.
    pub fn with_feed_task<'tcx, R>(
        &self,
        node: DepNode,
        tcx: TyCtxt<'tcx>,
        result: &R,
        hash_result: Option<fn(&mut StableHashState<'_>, &R) -> Fingerprint>,
        format_value_fn: fn(&R) -> String,
    ) -> DepNodeIndex {
        if let Some(data) = self.data.as_ref() {
            // The caller query has more dependencies than the node we are creating. We may
            // encounter a case where this created node is marked as green, but the caller query is
            // subsequently marked as red or recomputed. In this case, we will end up feeding a
            // value to an existing node.
            //
            // For sanity, we still check that the loaded stable hash and the new one match.
            if let Some(prev_index) = data.previous.node_to_index_opt(&node) {
                let dep_node_index = data.colors.current(prev_index);
                if let Some(dep_node_index) = dep_node_index {
                    incremental_verify_ich(
                        tcx,
                        data,
                        result,
                        prev_index,
                        hash_result,
                        format_value_fn,
                    );

                    #[cfg(debug_assertions)]
                    if hash_result.is_some() {
                        data.current.record_edge(
                            dep_node_index,
                            node,
                            data.prev_value_fingerprint_of(prev_index),
                        );
                    }

                    return dep_node_index;
                }
            }

            // `read_deps` calls the closure exactly once, with the current task's deps.
            let mut reads = SmallVec::<[DepNodeIndex; SMALL_READS_MAX]>::new();
            read_deps(|task_deps| match task_deps {
                TaskDepsRef::Allow(deps) => {
                    reads = SmallVec::from_slice(deps.lock().edges());
                }
                TaskDepsRef::EvalAlways => {
                    reads.push(DepNodeIndex::FOREVER_RED_NODE);
                }
                TaskDepsRef::Ignore => {}
                TaskDepsRef::Forbid => {
                    panic!("Cannot summarize when dependencies are not recorded.")
                }
            });

            data.hash_result_and_alloc_node(tcx, node, &reads, result, hash_result)
        } else {
            // Incremental compilation is turned off. We just execute the task
            // without tracking. We still provide a dep-node index that uniquely
            // identifies the task so that we have a cheap way of referring to
            // the query for self-profiling.
            self.next_virtual_depnode_index()
        }
    }
}

impl DepGraphData {
    fn assert_dep_node_not_yet_allocated_in_current_session<S: std::fmt::Display>(
        &self,
        sess: &Session,
        dep_node: &DepNode,
        msg: impl FnOnce() -> S,
    ) {
        if let Some(prev_index) = self.previous.node_to_index_opt(dep_node) {
            let color = self.colors.get(prev_index);
            let ok = match color {
                DepNodeColor::Unknown => true,
                DepNodeColor::Red => false,
                DepNodeColor::Green(..) => sess.opts.jobs.frontend.is_parallel(), // Other threads may mark this green
            };
            if !ok {
                panic!("{}", msg())
            }
        }
    }

    fn node_color(&self, dep_node: &DepNode) -> DepNodeColor {
        if let Some(prev_index) = self.previous.node_to_index_opt(dep_node) {
            self.colors.get(prev_index)
        } else {
            // This is a node that did not exist in the previous compilation session.
            DepNodeColor::Unknown
        }
    }

    /// Returns true if the given node has been marked as green during the
    /// current compilation session. Used in various assertions
    #[inline]
    pub fn is_index_green(&self, prev_index: SerializedDepNodeIndex) -> bool {
        matches!(self.colors.get(prev_index), DepNodeColor::Green(_))
    }

    #[inline]
    pub fn prev_value_fingerprint_of(&self, prev_index: SerializedDepNodeIndex) -> Fingerprint {
        self.previous.value_fingerprint_for_index(prev_index)
    }

    /// The number of incremental sessions in this graph's lineage, from
    /// [`SerializedDepGraph::session_count`]. Advances by one per successful
    /// session; a failed session does not commit a graph, so a re-run sees
    /// the same count.
    #[inline]
    pub fn session_count(&self) -> u64 {
        self.previous.session_count()
    }

    #[inline]
    pub(crate) fn prev_node_of(&self, prev_index: SerializedDepNodeIndex) -> &DepNode {
        self.previous.index_to_node(prev_index)
    }

    pub fn mark_debug_loaded_from_disk(&self, dep_node: DepNode) {
        self.debug_loaded_from_disk.lock().insert(dep_node);
    }

    /// This encodes a side effect by creating a node with an unique index and associating
    /// it with the node, for use in the next session.
    #[inline]
    fn encode_side_effect<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        side_effect: QuerySideEffect,
    ) -> DepNodeIndex {
        // Use `send_new` so we get an unique index, even though the dep node is not.
        let dep_node_index = self.current.encoder.send_new(
            DepNode {
                kind: DepKind::SideEffect,
                key_fingerprint: PackedFingerprint::from(Fingerprint::ZERO),
            },
            Fingerprint::ZERO,
            // We want the side effect node to always be red so it will be forced and run the
            // side effect.
            &[DepNodeIndex::FOREVER_RED_NODE],
        );
        tcx.query_system.side_effects.borrow_mut().insert(dep_node_index, side_effect);
        dep_node_index
    }

    /// This forces a side effect node green by running its side effect. `prev_index` would
    /// refer to a node created used `encode_side_effect` in the previous session.
    #[inline]
    fn force_side_effect<'tcx>(&self, tcx: TyCtxt<'tcx>, prev_index: SerializedDepNodeIndex) {
        with_deps(TaskDepsRef::Ignore, || {
            let side_effect = tcx
                .query_system
                .on_disk_cache
                .as_ref()
                .unwrap()
                .load_side_effect(tcx, prev_index)
                .unwrap();

            // Use `send_and_color` as `promote_node_and_deps_to_current` expects all
            // green dependencies. `send_and_color` will also prevent multiple nodes
            // being encoded for concurrent calls.
            let dep_node_index = self.current.encoder.send_and_color(
                prev_index,
                &self.colors,
                DepNode {
                    kind: DepKind::SideEffect,
                    key_fingerprint: PackedFingerprint::from(Fingerprint::ZERO),
                },
                Fingerprint::ZERO,
                &[DepNodeIndex::FOREVER_RED_NODE],
                true,
            );

            match &side_effect {
                QuerySideEffect::Diagnostic(diagnostic) => {
                    tcx.dcx().emit_diagnostic(diagnostic.clone());
                }
                QuerySideEffect::CheckFeature { symbol } => {
                    tcx.query_system.used_features.lock().insert(*symbol, dep_node_index);
                }
            }

            // This will just overwrite the same value for concurrent calls.
            tcx.query_system.side_effects.borrow_mut().insert(dep_node_index, side_effect);
        })
    }

    fn alloc_and_color_node(
        &self,
        key: DepNode,
        edges: &[DepNodeIndex],
        value_fingerprint: Option<Fingerprint>,
    ) -> DepNodeIndex {
        if let Some(prev_index) = self.previous.node_to_index_opt(&key) {
            // Determine the color and index of the new `DepNode`.
            let is_green = if let Some(value_fingerprint) = value_fingerprint {
                if value_fingerprint == self.previous.value_fingerprint_for_index(prev_index) {
                    // This is a green node: it existed in the previous compilation,
                    // its query was re-executed, and it has the same result as before.
                    true
                } else {
                    // This is a red node: it existed in the previous compilation, its query
                    // was re-executed, but it has a different result from before.
                    false
                }
            } else {
                // This is a red node, effectively: it existed in the previous compilation
                // session, its query was re-executed, but it doesn't compute a result hash
                // (i.e. it represents a `no_hash` query), so we have no way of determining
                // whether or not the result was the same as before.
                false
            };

            let value_fingerprint = value_fingerprint.unwrap_or(Fingerprint::ZERO);

            let dep_node_index = self.current.encoder.send_and_color(
                prev_index,
                &self.colors,
                key,
                value_fingerprint,
                edges,
                is_green,
            );

            #[cfg(debug_assertions)]
            self.current.record_edge(dep_node_index, key, value_fingerprint);

            dep_node_index
        } else {
            self.current.alloc_new_node(key, edges, value_fingerprint.unwrap_or(Fingerprint::ZERO))
        }
    }

    /// Push mode: is this previous-session node green by construction?
    #[inline]
    fn push_clean(&self, prev_index: SerializedDepNodeIndex) -> bool {
        self.suspects().is_some_and(|suspects| !suspects.is_suspect[prev_index.as_usize()])
    }

    #[inline]
    fn suspects(&self) -> Option<&Suspects> {
        self.codegen_refined
            .get()
            .or_else(|| self.refined.get())
            .or_else(|| self.push.get().map(|push| &push.suspects))
    }

    /// Push mode: the nodes of `base` that depend on something red, on a node in `red` or on an
    /// input that was not executed yet, without proven green nodes in between. Nothing is executed.
    fn propagate_red<'a>(
        &self,
        tcx: TyCtxt<'_>,
        base: &Suspects,
        red: impl Iterator<Item = &'a u32>,
    ) -> Suspects {
        let prev = &*self.previous;
        let idx = SerializedDepNodeIndex::from_u32;
        let deps = Dependents::new(prev);
        let mut is_suspect = vec![false; prev.index_space_len()];
        let mut list: Vec<u32> = Vec::new();
        let unknown = |i: u32| matches!(self.colors.get(idx(i)), DepNodeColor::Unknown);

        let add_dependents = |i: u32, is_suspect: &mut Vec<bool>, list: &mut Vec<u32>| {
            let is_suspect = Cell::from_mut(&mut is_suspect[..]).as_slice_of_cells();
            deps.for_each(
                prev,
                i as usize,
                |d| is_suspect[d].get() || !base.is_suspect[d],
                |d| {
                    if unknown(d as u32) {
                        is_suspect[d].set(true);
                        list.push(d as u32);
                    }
                },
            )
        };
        // The always-red node is a seed too.
        add_dependents(1, &mut is_suspect, &mut list);
        for &i in red {
            add_dependents(i, &mut is_suspect, &mut list);
        }
        for &i in &base.list {
            if tcx.is_eval_always(prev.index_to_node(idx(i)).kind)
                && unknown(i)
                && !is_suspect[i as usize]
            {
                is_suspect[i as usize] = true;
                list.push(i);
            }
        }
        let mut next = 0;
        while let Some(&i) = list.get(next) {
            next += 1;
            add_dependents(i, &mut is_suspect, &mut list);
        }
        Suspects { is_suspect, list }
    }

    /// Push mode: marks a node that is green by construction as green, without looking at its
    /// dependencies. Its side effects are replayed, as `try_mark_previous_green` would.
    fn mark_clean_green<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        prev_index: SerializedDepNodeIndex,
    ) -> Option<DepNodeIndex> {
        let index = DepNodeIndex::from_u32(prev_index.as_u32());
        match self.colors.try_set_color(prev_index, DesiredColor::Green { index }) {
            TrySetColorResult::Success => {
                if self.push.get().unwrap().reaches_side_effect[prev_index.as_usize()] {
                    self.replay_side_effects_below(tcx, prev_index);
                }
                Some(index)
            }
            TrySetColorResult::AlreadyGreen { index } => Some(index),
            TrySetColorResult::AlreadyRed => None,
        }
    }

    /// Push mode: marks a node green whose value has the same hash as before, as the metadata of
    /// another crate says. Its dependencies must have a color already.
    fn mark_green_by_hash<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        prev_index: SerializedDepNodeIndex,
    ) -> bool {
        let index = DepNodeIndex::from_u32(prev_index.as_u32());
        match self.colors.try_set_color(prev_index, DesiredColor::Green { index }) {
            TrySetColorResult::Success => {
                self.replay_side_effects_of(tcx, prev_index);
                true
            }
            TrySetColorResult::AlreadyGreen { .. } => true,
            TrySetColorResult::AlreadyRed => false,
        }
    }

    /// Replays the side effects of a clean node and of everything that it depends on. They must not
    /// wait until the session is finished: lint expectations and used features are checked before.
    fn replay_side_effects_below<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        prev_index: SerializedDepNodeIndex,
    ) {
        let reaches_side_effect = &self.push.get().unwrap().reaches_side_effect;
        let mut stack = vec![prev_index];
        while let Some(node) = stack.pop() {
            self.replay_side_effects_of(tcx, node);
            for dep in self.previous.edge_targets_from(node) {
                // Dependencies of a clean node are clean, and those with a color were handled when
                // they got it.
                if reaches_side_effect[dep.as_usize()]
                    && matches!(self.colors.get(dep), DepNodeColor::Unknown)
                {
                    let index = DepNodeIndex::from_u32(dep.as_u32());
                    if let TrySetColorResult::Success =
                        self.colors.try_set_color(dep, DesiredColor::Green { index })
                    {
                        stack.push(dep);
                    }
                }
            }
        }
    }

    fn replay_side_effects_of<'tcx>(&self, tcx: TyCtxt<'tcx>, prev_index: SerializedDepNodeIndex) {
        for dep in self.previous.edge_targets_from(prev_index) {
            if self.previous.index_to_node(dep).kind == DepKind::SideEffect
                && matches!(self.colors.get(dep), DepNodeColor::Unknown)
            {
                self.force_side_effect(tcx, dep);
            }
        }
    }

    /// Experimental (`-Zincremental-experiment-stats`): how far does "red" reach in the previous
    /// dep graph when propagated forward along reversed edges? Printed at the end of the session.
    #[allow(rustc::potential_query_instability)] // diagnostic output only, sorted
    fn print_red_reach_stats<'tcx>(&self, tcx: TyCtxt<'tcx>) {
        let start = std::time::Instant::now();
        let prev = &*self.previous;
        let n = prev.index_space_len();
        // Reverse adjacency (dependents) in CSR form.
        let mut offsets = vec![0u32; n + 1];
        let mut edge_count = 0usize;
        for i in 0..n {
            for t in prev.edge_targets_from(SerializedDepNodeIndex::from_usize(i)) {
                offsets[t.as_usize() + 1] += 1;
                edge_count += 1;
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut fill = offsets.clone();
        let mut dependents = vec![0u32; edge_count];
        for i in 0..n {
            for t in prev.edge_targets_from(SerializedDepNodeIndex::from_usize(i)) {
                let slot = &mut fill[t.as_usize()];
                dependents[*slot as usize] = i as u32;
                *slot += 1;
            }
        }
        let build = start.elapsed();

        let color = |i: usize| self.colors.get(SerializedDepNodeIndex::from_usize(i));
        let (mut green, mut red, mut unknown) = (0usize, 0usize, 0usize);
        for i in 0..n {
            match color(i) {
                DepNodeColor::Green(_) => green += 1,
                DepNodeColor::Red => red += 1,
                DepNodeColor::Unknown => unknown += 1,
            }
        }

        // `cutoff`: stop at nodes this session proved green (what executing reached nodes and
        // comparing their hashes would achieve); otherwise propagate through everything.
        let reach = |cutoff: bool| {
            let t = std::time::Instant::now();
            let mut seen = vec![false; n];
            let mut stack: Vec<u32> = Vec::new();
            for i in 0..n {
                if matches!(color(i), DepNodeColor::Red) {
                    seen[i] = true;
                    stack.push(i as u32);
                }
            }
            let mut by_kind: FxHashMap<DepKind, usize> = FxHashMap::default();
            let mut frontier: FxHashMap<DepKind, usize> = FxHashMap::default();
            let mut frontier_seen = vec![false; n];
            let mut count = 0usize;
            while let Some(i) = stack.pop() {
                let i = i as usize;
                count += 1;
                *by_kind
                    .entry(prev.index_to_node(SerializedDepNodeIndex::from_usize(i)).kind)
                    .or_default() += 1;
                for &d in &dependents[offsets[i] as usize..offsets[i + 1] as usize] {
                    let d = d as usize;
                    if cutoff && matches!(color(d), DepNodeColor::Green(_)) {
                        if !frontier_seen[d] {
                            frontier_seen[d] = true;
                            *frontier
                                .entry(
                                    prev.index_to_node(SerializedDepNodeIndex::from_usize(d)).kind,
                                )
                                .or_default() += 1;
                        }
                        continue;
                    }
                    if seen[d] {
                        continue;
                    }
                    seen[d] = true;
                    stack.push(d as u32);
                }
            }
            let mut kinds: Vec<_> = by_kind.into_iter().collect();
            kinds.sort_by(|a, b| b.1.cmp(&a.1));
            let mut frontier: Vec<_> = frontier.into_iter().collect();
            frontier.sort_by(|a, b| b.1.cmp(&a.1));
            if cutoff {
                eprintln!(
                    "DG-STATS green frontier (dependents of red that had to be re-executed and \
                     hash-compared): {} nodes; {}",
                    frontier.iter().map(|x| x.1).sum::<usize>(),
                    frontier
                        .iter()
                        .take(12)
                        .map(|(k, c)| format!("{k:?}={c}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            (count, kinds, t.elapsed())
        };
        eprintln!(
            "DG-STATS prev nodes {n}, edges {edge_count}; colors at end: green {green}, red {red}, \
             unknown {unknown}; reverse edges built in {build:?}"
        );
        for cutoff in [false, true] {
            let (count, kinds, t) = reach(cutoff);
            eprintln!(
                "DG-STATS reach from red ({}): {count} nodes in {t:?}; top kinds: {}",
                if cutoff { "stop at green" } else { "no cutoff" },
                kinds
                    .iter()
                    .take(12)
                    .map(|(k, c)| format!("{k:?}={c}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let _ = tcx;
    }

    fn promote_node_and_deps_to_current(
        &self,
        prev_index: SerializedDepNodeIndex,
        edges: &[DepNodeIndex],
    ) -> Option<DepNodeIndex> {
        let dep_node_index = self.current.encoder.send_promoted(prev_index, &self.colors, edges);

        #[cfg(debug_assertions)]
        if let Some(dep_node_index) = dep_node_index {
            self.current.record_edge(
                dep_node_index,
                *self.previous.index_to_node(prev_index),
                self.previous.value_fingerprint_for_index(prev_index),
            );
        }

        dep_node_index
    }
}

impl DepGraph {
    /// Experimental: the index of `dep_node` in the previous session's dep graph, if it existed.
    /// Used to load the previous value of a disk-cached query that is being recomputed.
    pub fn prev_index_of(&self, dep_node: &DepNode) -> Option<SerializedDepNodeIndex> {
        self.data.as_ref()?.previous.node_to_index_opt(dep_node)
    }

    /// Checks whether a previous work product exists for `v` and, if
    /// so, return the path that leads to it. Used to skip doing work.
    pub fn previous_work_product(&self, v: &WorkProductId) -> Option<WorkProduct> {
        self.data.as_ref().and_then(|data| data.previous_work_products.get(v).cloned())
    }

    pub fn debug_was_loaded_from_disk(&self, dep_node: DepNode) -> bool {
        self.data.as_ref().unwrap().debug_loaded_from_disk.lock().contains(&dep_node)
    }

    pub fn debug_dep_kind_was_loaded_from_disk(&self, dep_kind: DepKind) -> bool {
        // We only check if we have a dep node corresponding to the given dep kind.
        #[allow(rustc::potential_query_instability)]
        self.data
            .as_ref()
            .unwrap()
            .debug_loaded_from_disk
            .lock()
            .iter()
            .any(|node| node.kind == dep_kind)
    }

    pub fn node_color(&self, dep_node: &DepNode) -> DepNodeColor {
        if let Some(ref data) = self.data {
            return data.node_color(dep_node);
        }

        DepNodeColor::Unknown
    }

    pub fn try_mark_green<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_node: &DepNode,
    ) -> Option<(SerializedDepNodeIndex, DepNodeIndex)> {
        self.data()?.try_mark_green(tcx, dep_node)
    }

    /// Like [`Self::try_mark_green`], with `hint` as a guess of the index of `dep_node` in the
    /// previous session, which saves looking it up if it is right. Nodes keep their index from one
    /// session to the next in push mode, see [`Self::keeps_prev_indices`].
    pub fn try_mark_green_at<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_node: &DepNode,
        hint: u32,
    ) -> Option<(SerializedDepNodeIndex, DepNodeIndex)> {
        let data = self.data()?;
        let prev = &data.previous;
        if (hint as usize) < prev.index_space_len()
            && let prev_index = SerializedDepNodeIndex::from_u32(hint)
            && prev.index_to_node(prev_index) == dep_node
        {
            data.try_mark_prev_green(tcx, prev_index)
        } else {
            data.try_mark_green(tcx, dep_node)
        }
    }
}

impl DepGraphData {
    /// Try to mark a node index for the node dep_node.
    ///
    /// A node will have an index, when it's already been marked green, or when we can mark it
    /// green. This function will mark the current task as a reader of the specified node, when
    /// a node index can be found for that node.
    pub fn try_mark_green<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        dep_node: &DepNode,
    ) -> Option<(SerializedDepNodeIndex, DepNodeIndex)> {
        debug_assert!(!tcx.is_eval_always(dep_node.kind));

        // Return None if the dep node didn't exist in the previous session
        let prev_index = self.previous.node_to_index_opt(dep_node)?;

        debug_assert_eq!(self.previous.index_to_node(prev_index), dep_node);
        self.try_mark_prev_green(tcx, prev_index)
    }

    /// The part of [`Self::try_mark_green`] after the node was found in the previous session.
    fn try_mark_prev_green<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        prev_index: SerializedDepNodeIndex,
    ) -> Option<(SerializedDepNodeIndex, DepNodeIndex)> {
        match self.colors.get(prev_index) {
            DepNodeColor::Green(dep_node_index) => Some((prev_index, dep_node_index)),
            DepNodeColor::Red => None,
            DepNodeColor::Unknown => {
                // Push mode: nodes outside the suspect region are green by construction.
                if self.push_clean(prev_index) {
                    return self
                        .mark_clean_green(tcx, prev_index)
                        .map(|dep_node_index| (prev_index, dep_node_index));
                }

                // This DepNode and the corresponding query invocation existed
                // in the previous compilation session too, so we can try to
                // mark it as green by recursively marking all of its
                // dependencies green.

                // Reuse a per-worker buffer for the edges instead of allocating one per call.
                // The recursion gives it back empty: each `EdgeFrame` pops its edges on drop.
                let mut edge_buf = self.green_edge_buf.take();
                let result = self.try_mark_previous_green(tcx, prev_index, None, &mut edge_buf);
                debug_assert!(edge_buf.is_empty());
                self.green_edge_buf.set(edge_buf);
                result.map(|dep_node_index| (prev_index, dep_node_index))
            }
        }
    }

    /// Try to mark a dep-node which existed in the previous compilation session as green.
    #[instrument(skip(self, tcx, prev_dep_node_index, frame, edge_buf), level = "debug")]
    fn try_mark_previous_green<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        prev_dep_node_index: SerializedDepNodeIndex,
        frame: Option<&MarkFrame<'_>>,
        // Amortized buffer to store edges in.
        edge_buf: &mut Vec<DepNodeIndex>,
    ) -> Option<DepNodeIndex> {
        let mut edges = EdgeFrame::new(edge_buf);
        let frame = MarkFrame { index: prev_dep_node_index, parent: frame };

        // We never try to mark eval_always nodes as green
        debug_assert!(!tcx.is_eval_always(self.previous.index_to_node(prev_dep_node_index).kind));

        for parent_dep_node_index in self.previous.edge_targets_from(prev_dep_node_index) {
            match self.colors.get(parent_dep_node_index) {
                // This dependency has been marked as green before, we are still ok and can
                // continue checking the remaining dependencies.
                DepNodeColor::Green(parent_index) => {
                    edges.push(parent_index);
                    continue;
                }

                // This dependency's result is different to the previous compilation session. We
                // cannot mark this dep_node as green, so stop checking.
                DepNodeColor::Red => {
                    if red_cause_enabled() {
                        eprintln!(
                            "RED-CAUSE {:?} <- {:?}",
                            self.previous.index_to_node(prev_dep_node_index),
                            self.previous.index_to_node(parent_dep_node_index)
                        );
                    }
                    return None;
                }

                // We still need to determine this dependency's colour.
                DepNodeColor::Unknown => {}
            }

            let parent_dep_node = self.previous.index_to_node(parent_dep_node_index);

            // Push mode: nodes outside the suspect region are green by construction.
            if parent_dep_node.kind != DepKind::SideEffect
                && self.push_clean(parent_dep_node_index)
                && let Some(parent_index) = self.mark_clean_green(tcx, parent_dep_node_index)
            {
                edges.push(parent_index);
                continue;
            }

            // If this dependency isn't eval_always, try to mark it green recursively.
            if !tcx.is_eval_always(parent_dep_node.kind)
                && let Some(parent_index) = self.try_mark_previous_green(
                    tcx,
                    parent_dep_node_index,
                    Some(&frame),
                    // Pass the edge buffer to the recursive call.
                    // It will use an `EdgeFrame` to give it back unchanged.
                    edges.buf,
                )
            {
                edges.push(parent_index);
                continue;
            }

            // We failed to mark it green, so we try to force the query.
            if !tcx.try_force_from_dep_node(*parent_dep_node, parent_dep_node_index, &frame) {
                return None;
            }

            match self.colors.get(parent_dep_node_index) {
                DepNodeColor::Green(parent_index) => {
                    edges.push(parent_index);
                    continue;
                }
                DepNodeColor::Red => {
                    if red_cause_enabled() {
                        eprintln!(
                            "RED-CAUSE {:?} <- {:?}",
                            self.previous.index_to_node(prev_dep_node_index),
                            parent_dep_node
                        );
                    }
                    return None;
                }
                DepNodeColor::Unknown => {}
            }

            if tcx.dcx().has_errors_or_delayed_bugs().is_none() {
                panic!("try_mark_previous_green() - forcing failed to set a color");
            }

            // If the query we just forced has resulted in some kind of compilation error, we
            // cannot rely on the dep-node color having been properly updated. This means that the
            // query system has reached an invalid state. We let the compiler continue (by
            // returning `None`) so it can emit error messages and wind down, but rely on the fact
            // that this invalid state will not be persisted to the incremental compilation cache
            // because of compilation errors being present.
            return None;
        }

        // If we got here without hitting a `return` that means that all
        // dependencies of this DepNode could be marked as green. Therefore we
        // can also mark this DepNode as green.

        // There may be multiple threads trying to mark the same dep node green concurrently.

        // We allocating an entry for the node in the current dependency graph and
        // adding all the appropriate edges imported from the previous graph.
        //
        // `no_hash` nodes may fail this promotion due to already being conservatively colored red.
        let dep_node_index =
            self.promote_node_and_deps_to_current(prev_dep_node_index, edges.get())?;

        // ... and finally storing a "Green" entry in the color map.
        // Multiple threads can all write the same color here.

        Some(dep_node_index)
    }
}

impl DepGraph {
    /// Returns true if the given node has been marked as red during the
    /// current compilation session. Used in various assertions
    pub fn is_red(&self, dep_node: &DepNode) -> bool {
        matches!(self.node_color(dep_node), DepNodeColor::Red)
    }

    /// Returns true if the given node has been marked as green during the
    /// current compilation session. Used in various assertions
    pub fn is_green(&self, dep_node: &DepNode) -> bool {
        matches!(self.node_color(dep_node), DepNodeColor::Green(_))
    }

    pub fn assert_dep_node_not_yet_allocated_in_current_session<S: std::fmt::Display>(
        &self,
        sess: &Session,
        dep_node: &DepNode,
        msg: impl FnOnce() -> S,
    ) {
        if let Some(data) = &self.data {
            data.assert_dep_node_not_yet_allocated_in_current_session(sess, dep_node, msg)
        }
    }

    /// This method loads all on-disk cacheable query results into memory, so
    /// they can be written out to the new cache file again. Most query results
    /// will already be in memory but in the case where we marked something as
    /// green but then did not need the value, that value will never have been
    /// loaded from disk.
    ///
    /// This method will only load queries that will end up in the disk cache.
    /// Other queries will not be executed.
    pub fn exec_cache_promotions<'tcx>(&self, tcx: TyCtxt<'tcx>) {
        let _prof_timer = tcx.prof.generic_activity("incr_comp_query_cache_promotion");

        let data = self.data.as_ref().unwrap();
        if rustc_data_structures::incr_experiments::stats() {
            data.print_red_reach_stats(tcx);
        }
        if let Some(dropped) = data.delta_dropped.get() {
            // Nodes that were not marked in this session are green, unless they were dropped.
            for kind in (1..=DepKind::MAX).map(DepKind::from_u16) {
                let Some(promote_fn) = tcx.dep_kind_vtable(kind).promote_from_disk_fn else {
                    continue;
                };
                for prev_index in data.previous.nodes_of_kind(kind) {
                    let index = DepNodeIndex::from_u32(prev_index.as_u32());
                    match data.colors.get(prev_index) {
                        DepNodeColor::Red => continue,
                        DepNodeColor::Green(_) => {}
                        DepNodeColor::Unknown => {
                            if dropped.contains(&prev_index.as_u32()) {
                                continue;
                            }
                            data.colors.try_set_color(prev_index, DesiredColor::Green { index });
                        }
                    }
                    promote_fn(tcx, *data.previous.index_to_node(prev_index), prev_index, index);
                }
            }
            return;
        }
        for prev_index in data.colors.values.indices() {
            match data.colors.get(prev_index) {
                DepNodeColor::Green(dep_node_index) => {
                    let dep_node = data.previous.index_to_node(prev_index);
                    if let Some(promote_fn) =
                        tcx.dep_kind_vtable(dep_node.kind).promote_from_disk_fn
                    {
                        promote_fn(tcx, *dep_node, prev_index, dep_node_index)
                    };
                }
                DepNodeColor::Unknown | DepNodeColor::Red => {
                    // We can skip red nodes because a node can only be marked
                    // as red if the query result was recomputed and thus is
                    // already in memory.
                }
            }
        }
    }

    /// Push mode: nodes of the previous session have the same index in this session.
    pub fn keeps_prev_indices(&self) -> bool {
        self.data.as_ref().is_some_and(|data| data.current.encoder.identity())
    }

    /// Push mode, after [`Self::push_finish`]: is the result that the previous session stored for
    /// this node still the result of the query?
    pub fn prev_value_is_valid(&self, prev_index: SerializedDepNodeIndex) -> bool {
        let data = self.data.as_ref().unwrap();
        if prev_index.as_usize() >= data.previous.index_space_len() {
            return false;
        }
        match data.colors.get(prev_index) {
            DepNodeColor::Green(_) => true,
            DepNodeColor::Red => false,
            // Nodes that were not marked in this session are green, unless they were dropped.
            DepNodeColor::Unknown => {
                data.previous.index_to_node(prev_index).kind != DepKind::Null
                    && data
                        .delta_dropped
                        .get()
                        .is_some_and(|dropped| !dropped.contains(&prev_index.as_u32()))
            }
        }
    }

    /// Push mode, after [`Self::push_finish`]: the previous-session nodes for which
    /// [`Self::prev_value_is_valid`] is false, in no particular order. `None` if that is not known.
    pub fn prev_nodes_with_invalid_values(&self) -> Option<Vec<SerializedDepNodeIndex>> {
        let data = self.data.as_ref()?;
        let dropped = data.delta_dropped.get()?;
        let prev = &*data.previous;
        let unknown = |i| matches!(data.colors.get(i), DepNodeColor::Unknown);
        let mut invalid: Vec<_> = (0..prev.index_space_len())
            .map(SerializedDepNodeIndex::from_usize)
            .filter(|&i| matches!(data.colors.get(i), DepNodeColor::Red))
            .collect();
        invalid.extend(prev.nodes_of_kind(DepKind::Null).filter(|&i| unknown(i)));
        #[allow(rustc::potential_query_instability)] // the order does not matter
        invalid.extend(
            dropped
                .iter()
                .map(|&i| SerializedDepNodeIndex::from_u32(i))
                .filter(|&i| unknown(i) && prev.index_to_node(i).kind != DepKind::Null),
        );
        Some(invalid)
    }

    pub(crate) fn valid_prev_nodes_of_kind(
        &self,
        kind: DepKind,
        filter: impl Fn(SerializedDepNodeIndex) -> bool,
    ) -> Vec<SerializedDepNodeIndex> {
        let data = self.data.as_ref().unwrap();
        data.previous
            .nodes_of_kind(kind)
            .filter(|&i| filter(i) && self.prev_value_is_valid(i))
            .inspect(|&i| {
                // Mark it, so that the value can be verified.
                let index = DepNodeIndex::from_u32(i.as_u32());
                data.colors.try_set_color(i, DesiredColor::Green { index });
            })
            .collect()
    }

    pub(crate) fn finish_encoding(&self) -> FileEncodeResult {
        if let Some(data) = &self.data { data.current.encoder.finish(&data.current) } else { Ok(0) }
    }

    pub fn next_virtual_depnode_index(&self) -> DepNodeIndex {
        debug_assert!(self.data.is_none());
        let index = self.virtual_dep_node_index.fetch_add(1, Ordering::Relaxed);
        DepNodeIndex::from_u32(index)
    }
}

/// A "work product" is an intermediate result that we save into the
/// incremental directory for later re-use. The primary example are
/// the object files that we save for each partition at code
/// generation time.
///
/// Each work product is associated with a dep-node, representing the
/// process that produced the work-product. If that dep-node is found
/// to be dirty when we load up, then we will delete the work-product
/// at load time. If the work-product is found to be clean, then we
/// will keep a record in the `previous_work_products` list.
///
/// In addition, work products have an associated hash. This hash is
/// an extra hash that can be used to decide if the work-product from
/// a previous compilation can be re-used (in addition to the dirty
/// edges check).
///
/// As the primary example, consider the object files we generate for
/// each partition. In the first run, we create partitions based on
/// the symbols that need to be compiled. For each partition P, we
/// hash the symbols in P and create a `WorkProduct` record associated
/// with `DepNode::CodegenUnit(P)`; the hash is the set of symbols
/// in P.
///
/// The next time we compile, if the `DepNode::CodegenUnit(P)` is
/// judged to be clean (which means none of the things we read to
/// generate the partition were found to be dirty), it will be loaded
/// into previous work products. We will then regenerate the set of
/// symbols in the partition P and hash them (note that new symbols
/// may be added -- for example, new monomorphizations -- even if
/// nothing in P changed!). We will compare that hash against the
/// previous hash. If it matches up, we can reuse the object file.
#[derive(Clone, Debug, Encodable, Decodable)]
pub struct WorkProduct {
    pub cgu_name: String,
    /// Saved files associated with this CGU. In each key/value pair, the value is the path to the
    /// saved file and the key is some identifier for the type of file being saved.
    ///
    /// By convention, file extensions are currently used as identifiers, i.e. the key "o" maps to
    /// the object file's path, and "dwo" to the dwarf object file's path.
    pub saved_files: UnordMap<String, String>,
}

impl WorkProduct {
    /// The metadata work product is not produced by any CGU and thus its
    /// name cannot be derived from `CodegenUnit`. Both the writers and readers
    /// of the metadata work product use this constant to agree on the name.
    pub const METADATA_WORKPRODUCT_CGU_NAME: &str = "metadata";
}

pub type WorkProductMap = UnordMap<WorkProductId, WorkProduct>;

// Index type for `DepNodeData`'s edges.
rustc_index::newtype_index! {
    struct EdgeIndex {}
}

/// `CurrentDepGraph` stores the dependency graph for the current session. It
/// will be populated as we run queries or tasks. We never remove nodes from the
/// graph: they are only added.
///
/// The nodes in it are identified by a `DepNodeIndex`. We avoid keeping the nodes
/// in memory. This is important, because these graph structures are some of the
/// largest in the compiler.
///
/// For this reason, we avoid storing `DepNode`s more than once as map
/// keys. The `anon_node_to_index` map only contains nodes of anonymous queries not in the previous
/// graph, and we map nodes in the previous graph to indices via a two-step
/// mapping. `SerializedDepGraph` maps from `DepNode` to `SerializedDepNodeIndex`,
/// and the `prev_index_to_index` vector (which is more compact and faster than
/// using a map) maps from `SerializedDepNodeIndex` to `DepNodeIndex`.
///
/// This struct uses three locks internally. The `data`, `anon_node_to_index`,
/// and `prev_index_to_index` fields are locked separately. Operations that take
/// a `DepNodeIndex` typically just access the `data` field.
///
/// We only need to manipulate at most two locks simultaneously:
/// `anon_node_to_index` and `data`, or `prev_index_to_index` and `data`. When
/// manipulating both, we acquire `anon_node_to_index` or `prev_index_to_index`
/// first, and `data` second.
pub(super) struct CurrentDepGraph {
    encoder: GraphEncoder,
    anon_node_to_index: ShardedHashMap<DepNode, DepNodeIndex>,

    /// This is used to verify that value fingerprints do not change between the
    /// creation of a node and its recomputation.
    #[cfg(debug_assertions)]
    value_fingerprints: Lock<IndexVec<DepNodeIndex, Option<Fingerprint>>>,

    /// Used to trap when a specific edge is added to the graph.
    /// This is used for debug purposes and is only active with `debug_assertions`.
    #[cfg(debug_assertions)]
    forbidden_edge: Option<EdgeFilter>,

    /// Anonymous `DepNode`s are nodes whose IDs we compute from the list of
    /// their edges. This has the beneficial side-effect that multiple anonymous
    /// nodes can be coalesced into one without changing the semantics of the
    /// dependency graph. However, the merging of nodes can lead to a subtle
    /// problem during red-green marking: The color of an anonymous node from
    /// the current session might "shadow" the color of the node with the same
    /// ID from the previous session. In order to side-step this problem, we make
    /// sure that anonymous `NodeId`s allocated in different sessions don't overlap.
    /// This is implemented by mixing a session-key into the ID fingerprint of
    /// each anon node. The session-key is a hash of the number of previous sessions.
    anon_id_seed: Fingerprint,

    /// These are simple counters that are for profiling and
    /// debugging and only active with `debug_assertions`.
    pub(super) total_read_count: AtomicU64,
    pub(super) total_duplicate_read_count: AtomicU64,
}

impl CurrentDepGraph {
    fn new(
        session: &Session,
        prev_index_space_len: usize,
        encoder: FileEncoder,
        previous: Arc<SerializedDepGraph>,
        store_config: Option<StoreConfig>,
    ) -> Self {
        let mut stable_hasher = StableHasher::new();
        previous.session_count().hash(&mut stable_hasher);
        let anon_id_seed = stable_hasher.finish();

        #[cfg(debug_assertions)]
        let forbidden_edge = match env::var("RUST_FORBID_DEP_GRAPH_EDGE") {
            Ok(s) => match EdgeFilter::new(&s) {
                Ok(f) => Some(f),
                Err(err) => panic!("RUST_FORBID_DEP_GRAPH_EDGE invalid: {}", err),
            },
            Err(_) => None,
        };

        let new_node_count_estimate = 102 * previous.live_node_count() / 100 + 200;

        CurrentDepGraph {
            encoder: GraphEncoder::new(
                session,
                encoder,
                prev_index_space_len,
                previous,
                store_config,
            ),
            anon_node_to_index: ShardedHashMap::with_capacity(
                3 * new_node_count_estimate / 100, // Reserve capacity for 3% anon nodes
            ),
            anon_id_seed,
            #[cfg(debug_assertions)]
            forbidden_edge,
            #[cfg(debug_assertions)]
            value_fingerprints: Lock::new(IndexVec::from_elem_n(None, new_node_count_estimate)),
            total_read_count: AtomicU64::new(0),
            total_duplicate_read_count: AtomicU64::new(0),
        }
    }

    #[cfg(debug_assertions)]
    fn record_edge(
        &self,
        dep_node_index: DepNodeIndex,
        key: DepNode,
        value_fingerprint: Fingerprint,
    ) {
        if let Some(forbidden_edge) = &self.forbidden_edge {
            forbidden_edge.index_to_node.lock().insert(dep_node_index, key);
        }
        let prior_value_fingerprint = *self
            .value_fingerprints
            .lock()
            .get_or_insert_with(dep_node_index, || value_fingerprint);
        assert_eq!(prior_value_fingerprint, value_fingerprint, "Unstable fingerprints for {key:?}");
    }

    /// Writes the node to the current dep-graph and allocates a `DepNodeIndex` for it.
    /// Assumes that this is a node that has no equivalent in the previous dep-graph.
    #[inline(always)]
    fn alloc_new_node(
        &self,
        key: DepNode,
        edges: &[DepNodeIndex],
        value_fingerprint: Fingerprint,
    ) -> DepNodeIndex {
        let dep_node_index = self.encoder.send_new(key, value_fingerprint, edges);

        #[cfg(debug_assertions)]
        self.record_edge(dep_node_index, key, value_fingerprint);

        dep_node_index
    }
}

#[derive(Debug, Clone, Copy)]
pub enum TaskDepsRef<'a> {
    /// New dependencies can be added to the
    /// `TaskDeps`. This is used when executing a 'normal' query
    /// (no `eval_always` modifier)
    Allow(&'a Lock<TaskDeps>),
    /// This is used when executing an `eval_always` query. We don't
    /// need to track dependencies for a query that's always
    /// re-executed -- but we need to know that this is an `eval_always`
    /// query in order to emit dependencies to `DepNodeIndex::FOREVER_RED_NODE`
    /// when directly feeding other queries.
    EvalAlways,
    /// New dependencies are ignored. This is also used for `dep_graph.with_ignore`.
    Ignore,
    /// Any attempt to add new dependencies will cause a panic.
    /// This is used when decoding a query result from disk,
    /// to ensure that the decoding process doesn't itself
    /// require the execution of any queries.
    Forbid,
}

#[derive(Debug)]
pub struct TaskDeps {
    #[cfg(debug_assertions)]
    node: Option<DepNode>,

    reads: TaskReads,
}

impl TaskDeps {
    #[inline]
    fn new(#[cfg(debug_assertions)] node: Option<DepNode>) -> Self {
        TaskDeps {
            #[cfg(debug_assertions)]
            node,
            reads: TaskReads::new(),
        }
    }

    /// The task's deduplicated reads, in first-read order.
    #[inline]
    fn edges(&self) -> &[DepNodeIndex] {
        self.reads.edges()
    }
}

// A data structure that stores Option<DepNodeColor> values as a contiguous
// array, using one u32 per entry.
pub(super) struct DepNodeColorMap {
    values: IndexVec<SerializedDepNodeIndex, AtomicU32>,
}

// All values below `COMPRESSED_RED` are green.
const COMPRESSED_RED: u32 = u32::MAX - 1;
const COMPRESSED_UNKNOWN: u32 = u32::MAX;

impl DepNodeColorMap {
    fn new(size: usize) -> DepNodeColorMap {
        debug_assert!(COMPRESSED_RED > DepNodeIndex::MAX_AS_U32);
        DepNodeColorMap { values: (0..size).map(|_| AtomicU32::new(COMPRESSED_UNKNOWN)).collect() }
    }

    #[inline]
    pub(super) fn current(&self, index: SerializedDepNodeIndex) -> Option<DepNodeIndex> {
        let value = self.values[index].load(Ordering::Relaxed);
        if value <= DepNodeIndex::MAX_AS_U32 { Some(DepNodeIndex::from_u32(value)) } else { None }
    }

    /// Atomically sets the color of a previous-session dep node to either green
    /// or red, if it has not already been colored.
    ///
    /// If the node already has a color, the new color is ignored, and the
    /// return value indicates the existing color.
    #[inline(always)]
    pub(super) fn try_set_color(
        &self,
        prev_index: SerializedDepNodeIndex,
        color: DesiredColor,
    ) -> TrySetColorResult {
        match self.values[prev_index].compare_exchange(
            COMPRESSED_UNKNOWN,
            match color {
                DesiredColor::Red => COMPRESSED_RED,
                DesiredColor::Green { index } => index.as_u32(),
            },
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => TrySetColorResult::Success,
            Err(COMPRESSED_RED) => TrySetColorResult::AlreadyRed,
            Err(index) => TrySetColorResult::AlreadyGreen { index: DepNodeIndex::from_u32(index) },
        }
    }

    #[inline]
    pub(super) fn get(&self, index: SerializedDepNodeIndex) -> DepNodeColor {
        let value = self.values[index].load(Ordering::Acquire);
        // Green is by far the most common case. Check for that first so we can succeed with a
        // single comparison.
        if value < COMPRESSED_RED {
            DepNodeColor::Green(DepNodeIndex::from_u32(value))
        } else if value == COMPRESSED_RED {
            DepNodeColor::Red
        } else {
            debug_assert_eq!(value, COMPRESSED_UNKNOWN);
            DepNodeColor::Unknown
        }
    }
}

/// The color that [`DepNodeColorMap::try_set_color`] should try to apply to a node.
#[derive(Clone, Copy, Debug)]
pub(super) enum DesiredColor {
    /// Try to mark the node red.
    Red,
    /// Try to mark the node green, associating it with a current-session node index.
    Green { index: DepNodeIndex },
}

/// Return value of [`DepNodeColorMap::try_set_color`], indicating success or failure,
/// and (on failure) what the existing color is.
#[derive(Clone, Copy, Debug)]
pub(super) enum TrySetColorResult {
    /// The [`DesiredColor`] was freshly applied to the node.
    Success,
    /// Coloring failed because the node was already marked red.
    AlreadyRed,
    /// Coloring failed because the node was already marked green,
    /// and corresponds to node `index` in the current-session dep graph.
    AlreadyGreen { index: DepNodeIndex },
}

#[inline(never)]
#[cold]
pub(crate) fn print_markframe_trace(graph: &DepGraph, frame: &MarkFrame<'_>) {
    let data = graph.data.as_ref().unwrap();

    eprintln!("there was a panic while trying to force a dep node");
    eprintln!("try_mark_green dep node stack:");

    let mut i = 0;
    let mut current = Some(frame);
    while let Some(frame) = current {
        let node = data.previous.index_to_node(frame.index);
        eprintln!("#{i} {node:?}");
        current = frame.parent;
        i += 1;
    }

    eprintln!("end of try_mark_green dep node stack");
}

#[cold]
#[inline(never)]
fn panic_on_forbidden_read(data: &DepGraphData, dep_node_index: DepNodeIndex) -> ! {
    // We have to do an expensive reverse-lookup of the DepNode that
    // corresponds to `dep_node_index`, but that's OK since we are about
    // to ICE anyway.
    let mut dep_node = None;

    // First try to find the dep node among those that already existed in the
    // previous session and has been marked green
    for prev_index in data.colors.values.indices() {
        if data.colors.current(prev_index) == Some(dep_node_index) {
            dep_node = Some(*data.previous.index_to_node(prev_index));
            break;
        }
    }

    let dep_node = dep_node.map_or_else(
        || format!("with index {:?}", dep_node_index),
        |dep_node| format!("`{:?}`", dep_node),
    );

    panic!(
        "Error: trying to record dependency on DepNode {dep_node} in a \
         context that does not allow it (e.g. during query deserialization). \
         The most common case of recording a dependency on a DepNode `foo` is \
         when the corresponding query `foo` is invoked. Invoking queries is not \
         allowed as part of loading something from the incremental on-disk cache. \
         See <https://github.com/rust-lang/rust/pull/91919>."
    )
}

impl<'tcx> TyCtxt<'tcx> {
    /// Return whether this kind always require evaluation.
    #[inline(always)]
    fn is_eval_always(self, kind: DepKind) -> bool {
        self.dep_kind_vtable(kind).is_eval_always
    }
}

/// Push mode: can this node of the previous session be executed before anything asked for it?
///
/// Most queries may only be executed once the dependencies that the asking query read before
/// them are known to be unchanged. `const_conditions` of a function that is no longer `const`
/// is a compiler bug for example, and so is `type_of` of an anonymous constant before the query
/// that feeds it ran. Only list queries here that are valid for every definition that exists,
/// or check that the current session is going to ask for the key.
fn can_run_early(tcx: TyCtxt<'_>, node: &DepNode) -> bool {
    match node.kind {
        // Lookups in the results of name resolution.
        DepKind::expn_that_defined
        | DepKind::extern_mod_stmt_cnum
        | DepKind::stripped_cfg_items
        | DepKind::resolver_effective_visibilities
        | DepKind::maybe_unused_trait_imports
        | DepKind::all_local_trait_impls
        | DepKind::local_trait_impls
        | DepKind::macro_reachable_adts => true,
        // Works for every kind of HIR owner. It creates definitions, so it is red in every session.
        DepKind::resolve_bound_vars => node
            .extract_def_id(tcx)
            .and_then(|d| d.as_local())
            .is_some_and(|d| tcx.opt_hir_owner_nodes(d).is_some()),
        // The analysis asks for these for every body. Anonymous constants are left out because
        // their type is fed, and other constants because they do not always have MIR.
        DepKind::typeck_root | DepKind::thir_body | DepKind::mir_built => {
            let Some(def_id) = node.extract_def_id(tcx).and_then(|d| d.as_local()) else {
                return false;
            };
            let root = tcx.typeck_root_def_id_local(def_id);
            let is_body = |d| tcx.hir_maybe_body_owned_by(d).is_some();
            matches!(
                tcx.def_kind(root),
                DefKind::Fn | DefKind::AssocFn | DefKind::Static { nested: false, .. }
            ) && is_body(root)
                && (def_id == root
                    || node.kind != DepKind::typeck_root
                        && tcx.def_kind(def_id) == DefKind::Closure
                        && is_body(def_id))
        }
        // Decoded from the metadata of another crate. Running them decides whether what was read
        // from a changed crate is the same, instead of making everything that read it a suspect.
        // A definition that is gone can't be recovered, and one whose entry is missing now would
        // panic: both stay suspects.
        _ => {
            if tcx.key_fingerprint_style(node.kind) != super::KeyFingerprintStyle::DefPathHash {
                return false;
            }
            // Crates that are loaded later in the session can't be looked up yet.
            let crate_id =
                rustc_hir::def_id::DefPathHash(node.key_fingerprint.into()).stable_crate_id();
            crate_id != tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE)
                && tcx.untracked().stable_crate_ids.read().contains_key(&crate_id)
                && node
                    .extract_def_id(tcx)
                    .is_some_and(|def_id| tcx.extern_query_decodes(node.kind, def_id))
        }
    }
}

/// Reverse adjacency of the previous graph in CSR form: the dependents of node `i` are
/// `dependents[offsets[i]..offsets[i + 1]]`.
fn build_dependents(prev: &SerializedDepGraph) -> (Vec<u32>, Vec<u32>) {
    let n = prev.index_space_len();
    let mut offsets = vec![0u32; n + 1];
    for i in 0..n {
        for t in prev.edge_targets_from(SerializedDepNodeIndex::from_usize(i)) {
            offsets[t.as_usize() + 1] += 1;
        }
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut fill = offsets.clone();
    let mut dependents = vec![0u32; offsets[n] as usize];
    for i in 0..n {
        for t in prev.edge_targets_from(SerializedDepNodeIndex::from_usize(i)) {
            let slot = &mut fill[t.as_usize()];
            dependents[*slot as usize] = i as u32;
            *slot += 1;
        }
    }
    (offsets, dependents)
}

impl DepGraph {
    /// Experimental push mode (`-Zincremental-push-dep-graph`). Called once the inputs are known
    /// (after lowering). Starts from the previous-session nodes that are red so far, and from
    /// inputs (`eval_always` nodes) that have not been executed yet, and walks forward along
    /// reversed edges. A dependent that is valid to execute whatever changed (see
    /// [`can_run_early`]) is re-executed and its result hash compared: if equal it is green and
    /// propagation stops there, otherwise propagation continues through it. All other dependents
    /// are only marked suspect and propagation continues through them. Afterwards, every node not
    /// marked suspect is green by construction, and `try_mark_green` answers for it without walking
    /// its dependencies. Suspect nodes are decided on demand, with their dependencies checked in
    /// order, so a query is never executed for a key that nothing would ask it for any more.
    #[allow(rustc::potential_query_instability)] // stats output only, sorted
    pub fn push_propagate<'tcx>(&self, tcx: TyCtxt<'tcx>) {
        let Some(data) = &self.data else { return };
        if !data.current.encoder.identity() || data.push.get().is_some() {
            return;
        }
        let _prof_timer = tcx.prof.generic_activity("push_dg_propagate");
        let start = std::time::Instant::now();
        let prev = &*data.previous;
        let n = prev.index_space_len();
        let idx = SerializedDepNodeIndex::from_usize;
        let deps = Dependents::new(prev);
        let built = start.elapsed();

        let mut suspect = vec![false; n];
        let mut pending = vec![false; n];
        let mut queued = vec![false; n];
        let mut deferred = vec![false; n];
        let mut queue: std::collections::VecDeque<u32> = Default::default();

        fn enqueue_dependents(
            i: usize,
            deps: &Dependents<'_>,
            prev: &SerializedDepGraph,
            colors: &DepNodeColorMap,
            queued: &mut [bool],
            queue: &mut std::collections::VecDeque<u32>,
        ) {
            let queued = Cell::from_mut(queued).as_slice_of_cells();
            deps.for_each(
                prev,
                i,
                |d| queued[d].get(),
                |d| {
                    let di = SerializedDepNodeIndex::from_usize(d);
                    // Side effect nodes depend on the always-red node; they are replayed, not
                    // propagated through.
                    if prev.index_to_node(di).kind == DepKind::SideEffect
                        || matches!(colors.get(di), DepNodeColor::Green(_))
                    {
                        return;
                    }
                    queued[d].set(true);
                    queue.push_back(d as u32);
                },
            )
        }

        let (mut seeds_red, mut seeds_pending) = (0usize, 0usize);
        let (mut inputs_green, mut inputs_red) = (0usize, 0usize);
        let mut red_kinds: FxHashMap<DepKind, usize> = FxHashMap::default();
        let mut forced_time: FxHashMap<DepKind, (usize, std::time::Duration)> =
            FxHashMap::default();
        let mut pending_kinds: FxHashMap<DepKind, usize> = FxHashMap::default();
        for kind in (1..=DepKind::MAX).map(DepKind::from_u16) {
            if kind == DepKind::SideEffect || !tcx.is_eval_always(kind) {
                continue;
            }
            for di in prev.nodes_of_kind(kind) {
                let i = di.as_usize();
                if i < 2 || !matches!(data.colors.get(di), DepNodeColor::Unknown) {
                    continue;
                }
                // Execute inputs that have not run yet, except the late roots of the
                // pipeline, so that their dependents can be decided now.
                let late = matches!(
                    kind,
                    DepKind::required_analysis
                        | DepKind::collect_and_partition_mono_items
                        | DepKind::mono_item_graph
                        | DepKind::check_expectations
                        | DepKind::diagnostic_hir_wf_check
                        | DepKind::all_canonical_symbols
                        // Only valid for modules, and a module can become something else.
                        | DepKind::doc_link_resolutions
                        | DepKind::doc_link_traits_in_scope
                );
                let vtable = tcx.dep_kind_vtable(kind);
                if !late
                    && vtable.force_from_dep_node_fn.is_some()
                    && vtable.key_fingerprint_style.is_maybe_recoverable()
                {
                    let node = *prev.index_to_node(di);
                    let frame = MarkFrame { index: di, parent: None };
                    let t = std::time::Instant::now();
                    tcx.try_force_from_dep_node(node, di, &frame);
                    let e = forced_time.entry(kind).or_insert((0usize, std::time::Duration::ZERO));
                    e.0 += 1;
                    e.1 += t.elapsed();
                    match data.colors.get(di) {
                        DepNodeColor::Green(_) => {
                            inputs_green += 1;
                            continue;
                        }
                        // Picked up from the log below.
                        DepNodeColor::Red => {
                            inputs_red += 1;
                            continue;
                        }
                        DepNodeColor::Unknown => {}
                    }
                }
                seeds_pending += 1;
                *pending_kinds.entry(kind).or_default() += 1;
                pending[i] = true;
                queued[i] = true;
                queue.push_back(i as u32);
            }
        }
        let seeds = data.current.encoder.take_red_log();
        for &i in &seeds {
            seeds_red += 1;
            *red_kinds.entry(prev.index_to_node(idx(i as usize)).kind).or_default() += 1;
            if !queued[i as usize] {
                queued[i as usize] = true;
                queue.push_back(i);
            }
        }
        // The always-red node is a seed too.
        enqueue_dependents(1, &deps, prev, &data.colors, &mut queued, &mut queue);

        let (mut red, mut forced_green, mut forced_red, mut already_green) = (0, 0, 0, 0);
        let mut hash_green = 0;
        let mut suspect_list = Vec::new();
        let mut unresolved: FxHashMap<DepKind, usize> = FxHashMap::default();
        // Suspects with a red dependency: where deciding nodes stopped.
        let mut frontier: FxHashMap<DepKind, usize> = FxHashMap::default();
        while let Some(d) = queue.pop_front() {
            let d = d as usize;
            let di = idx(d);
            match data.colors.get(di) {
                DepNodeColor::Green(_) => {
                    already_green += 1;
                    continue;
                }
                DepNodeColor::Red => {
                    red += 1;
                    enqueue_dependents(d, &deps, prev, &data.colors, &mut queued, &mut queue);
                    continue;
                }
                DepNodeColor::Unknown => {}
            }
            let node = *prev.index_to_node(di);
            let vtable = tcx.dep_kind_vtable(node.kind);
            // Re-execute only when a dependency is red (as `try_mark_previous_green` would).
            // A node reached only through suspect nodes stays suspect and is decided on demand.
            let has_red_dep =
                prev.edge_targets_from(di).any(|t| matches!(data.colors.get(t), DepNodeColor::Red));
            // The backend asks for these after analysis succeeded and everything else is decided.
            let late = matches!(
                node.kind,
                DepKind::mono_item_graph
                    | DepKind::mono_item_partitions_incr
                    | DepKind::codegen_unit_list
                    | DepKind::codegen_unit
                    | DepKind::exported_generic_keys
            ) || node.kind == DepKind::exported_generic_symbols
                // The ones of other crates are decoded from their metadata.
                && rustc_hir::def_id::DefPathHash(node.key_fingerprint.into()).stable_crate_id()
                    == tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE);
            let forceable = has_red_dep
                && !late
                && !pending[d]
                && !vtable.is_eval_always
                && vtable.force_from_dep_node_fn.is_some()
                && vtable.key_fingerprint_style.is_maybe_recoverable()
                && !prev.edge_targets_from(di).any(|t| {
                    pending[t.as_usize()] && matches!(data.colors.get(t), DepNodeColor::Unknown)
                })
                && can_run_early(tcx, &node);
            // The metadata of the crate may have the hash of the value: if it is the same as before,
            // the node is green without decoding the value.
            if forceable
                && let Some(def_id) = node.extract_def_id(tcx)
                && !def_id.is_local()
                && let Some(hash) = tcx.extern_query_fingerprint(node.kind, def_id)
                && hash == prev.value_fingerprint_for_index(di)
                // Then nothing below it needs its side effects replayed.
                && prev
                    .edge_targets_from(di)
                    .all(|t| !matches!(data.colors.get(t), DepNodeColor::Unknown))
                && data.mark_green_by_hash(tcx, di)
            {
                hash_green += 1;
                continue;
            }
            if forceable {
                let frame = MarkFrame { index: di, parent: None };
                let t = std::time::Instant::now();
                tcx.try_force_from_dep_node(node, di, &frame);
                let e = forced_time.entry(node.kind).or_insert((0usize, std::time::Duration::ZERO));
                e.0 += 1;
                e.1 += t.elapsed();
                match data.colors.get(di) {
                    DepNodeColor::Green(_) => {
                        forced_green += 1;
                        continue;
                    }
                    DepNodeColor::Red => {
                        forced_red += 1;
                        if red_cause_enabled() {
                            eprintln!("PUSH-DG forced red: {node:?}");
                        }
                        enqueue_dependents(d, &deps, prev, &data.colors, &mut queued, &mut queue);
                        continue;
                    }
                    DepNodeColor::Unknown => {}
                }
            }
            // A definition that a query created gets nodes that depend on the always-red node and
            // cannot be executed. They are decided when that query has run. It depends on the
            // always-red node as well, so it is in the queue already.
            if !vtable.is_eval_always
                && !late
                && !deferred[d]
                && vtable.force_from_dep_node_fn.is_some()
                && prev.edge_targets_from(di).any(|t| t.as_usize() == 1)
            {
                deferred[d] = true;
                queue.push_back(d as u32);
                continue;
            }
            suspect[d] = true;
            suspect_list.push(d as u32);
            *unresolved.entry(node.kind).or_default() += 1;
            if has_red_dep {
                *frontier.entry(node.kind).or_default() += 1;
            }
            enqueue_dependents(d, &deps, prev, &data.colors, &mut queued, &mut queue);
        }

        let mut reaches_side_effect = vec![false; n];
        let mut stack: Vec<usize> =
            prev.nodes_of_kind(DepKind::SideEffect).map(|i| i.as_usize()).collect();
        while let Some(i) = stack.pop() {
            let reaches = Cell::from_mut(&mut reaches_side_effect[..]).as_slice_of_cells();
            deps.for_each(
                prev,
                i,
                |d| reaches[d].get(),
                |d| {
                    if !reaches[d].replace(true) {
                        stack.push(d);
                    }
                },
            );
        }
        drop(deps);

        if push_stats_enabled() {
            let fmt = |m: FxHashMap<DepKind, usize>| {
                let mut v: Vec<_> = m.into_iter().collect();
                v.sort_by(|a, b| b.1.cmp(&a.1));
                let total: usize = v.iter().map(|x| x.1).sum();
                let top = v
                    .iter()
                    .take(12)
                    .map(|(k, c)| format!("{k:?}={c}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("{total} ({top})")
            };
            eprintln!(
                "PUSH-DG propagate: {:?} (reverse edges {built:?}); seeds: red {seeds_red}, \
                 pending inputs {seeds_pending} {}; reached: red {red}, already green \
                 {already_green}, re-executed green {forced_green}, re-executed red \
                 {forced_red}, green by stored hash {hash_green}; suspect (unresolved) {}",
                start.elapsed(),
                fmt(pending_kinds),
                fmt(unresolved),
            );
            eprintln!("PUSH-DG red seeds by kind: {}", fmt(red_kinds));
            // With `-Zincremental-red-cause`: why suspects of the most common kinds are suspects.
            let mut top_kinds: Vec<_> = frontier.iter().map(|(&kind, &n)| (n, kind)).collect();
            top_kinds.sort_by(|a, b| b.0.cmp(&a.0));
            top_kinds.truncate(if red_cause_enabled() { 3 } else { 0 });
            eprintln!("PUSH-DG suspect frontier by kind: {}", fmt(frontier));
            for (_, kind) in top_kinds {
                let of_kind = suspect_list.iter().copied().filter(|&d| {
                    prev.index_to_node(SerializedDepNodeIndex::from_u32(d)).kind == kind
                });
                for start in of_kind.take(2) {
                    let mut chain = Vec::new();
                    let mut cur = SerializedDepNodeIndex::from_u32(start);
                    loop {
                        chain.push(format!("{:?}", prev.index_to_node(cur).kind));
                        let deps: Vec<_> = prev.edge_targets_from(cur).collect();
                        if let Some(&r) =
                            deps.iter().find(|&&t| matches!(data.colors.get(t), DepNodeColor::Red))
                        {
                            chain.push(format!("RED {:?}", prev.index_to_node(r)));
                            break;
                        }
                        match deps.iter().find(|&&t| suspect[t.as_usize()]) {
                            Some(&t) if chain.len() < 16 => cur = t,
                            Some(_) => break,
                            None => {
                                chain.push("(no suspect or red dep)".into());
                                break;
                            }
                        }
                    }
                    eprintln!("PUSH-DG why: {}", chain.join(" <- "));
                }
            }
            let mut ft: Vec<_> = forced_time.into_iter().collect();
            ft.sort_by(|a, b| b.1.1.cmp(&a.1.1));
            eprintln!(
                "PUSH-DG inputs executed: green {inputs_green}, red {inputs_red}; executed by kind \
                 (count, time): {}",
                ft.iter()
                    .take(15)
                    .map(|(k, (c, t))| format!("{k:?}={c}/{:.1}ms", t.as_secs_f64() * 1e3))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let suspects = Suspects { is_suspect: suspect, list: suspect_list };
        let _ = data.push.set(PushState { suspects, red: seeds, reaches_side_effect });
    }

    /// Experimental push mode: propagates red a second time. Much of what was suspect in
    /// [`Self::push_propagate`] has been decided since then, so this leaves only those suspects
    /// that depend on something that is red or that is still undecided, without proven green
    /// nodes in between. Nothing is executed here.
    pub fn push_refine(&self, tcx: TyCtxt<'_>) {
        let Some(data) = &self.data else { return };
        let Some(push) = data.push.get() else { return };
        if data.refined.get().is_some() {
            return;
        }
        let start = std::time::Instant::now();
        let mut phases = Phases::start();
        let later = data.current.encoder.take_red_log();
        let red = push.red.len() + later.len();
        let suspects = data.propagate_red(tcx, &push.suspects, push.red.iter().chain(&later));
        if push_stats_enabled() {
            eprintln!(
                "PUSH-DG refine: {:?}; red {red}, suspects {} -> {}",
                start.elapsed(),
                push.suspects.list.len(),
                suspects.list.len(),
            );
        }
        let _ = data.refined.set(suspects);
        phases.done("second push");
    }

    /// Experimental push mode: propagates red a third time before codegen decides which codegen
    /// units to reuse. `is_codegened_item` is decided first: it is valid for every definition, and
    /// the codegen units depend on it for every item that they contain. Afterwards a codegen unit
    /// that nothing red reaches is green by construction, and its dependencies are not walked.
    pub fn push_refine_codegen(&self, tcx: TyCtxt<'_>) {
        let Some(data) = &self.data else { return };
        let (Some(push), Some(refined)) = (data.push.get(), data.refined.get()) else { return };
        if data.codegen_refined.get().is_some() {
            return;
        }
        let start = std::time::Instant::now();
        let prev = &*data.previous;
        let idx = SerializedDepNodeIndex::from_u32;
        for &i in &refined.list {
            let node = prev.index_to_node(idx(i));
            if node.kind == DepKind::is_codegened_item
                && matches!(data.colors.get(idx(i)), DepNodeColor::Unknown)
                && data.try_mark_green(tcx, node).is_none()
                && matches!(data.colors.get(idx(i)), DepNodeColor::Unknown)
            {
                let frame = MarkFrame { index: idx(i), parent: None };
                tcx.try_force_from_dep_node(*node, idx(i), &frame);
            }
        }
        // Everything that turned red was a suspect of the first propagation.
        data.current.encoder.take_red_log();
        let red: Vec<u32> = push
            .suspects
            .list
            .iter()
            .copied()
            .filter(|&i| matches!(data.colors.get(idx(i)), DepNodeColor::Red))
            .chain(push.red.iter().copied())
            .collect();
        let suspects = data.propagate_red(tcx, refined, red.iter());
        if push_stats_enabled() {
            eprintln!(
                "PUSH-DG codegen refine: {:?}; red {}, suspects {} -> {}",
                start.elapsed(),
                red.len(),
                refined.list.len(),
                suspects.list.len(),
            );
        }
        let _ = data.codegen_refined.set(suspects);
    }

    /// Whether red was propagated in this session.
    pub fn push_active(&self) -> bool {
        self.data.as_ref().is_some_and(|data| data.push.get().is_some())
    }

    /// The nodes of the previous session of this kind that are not green by construction. `None`
    /// if that is not known.
    pub fn suspects_of_kind(&self, kind: DepKind) -> Option<Vec<DepNode>> {
        let data = self.data.as_ref()?;
        let suspects = data.refined.get()?;
        // Otherwise nodes that nothing marked are lost, see `push_finish`.
        if !data.current.encoder.delta() {
            return None;
        }
        let nodes = suspects
            .list
            .iter()
            .map(|&i| data.previous.index_to_node(SerializedDepNodeIndex::from_u32(i)));
        Some(nodes.filter(|node| node.kind == kind).copied().collect())
    }

    /// Makes the current task depend on those dependencies of this kind that `node` had in the
    /// previous session and that are green by construction. Returns their number. They are not
    /// marked green, [`Self::push_finish`] keeps them.
    #[inline(never)]
    pub fn read_clean_deps_of(&self, node: &DepNode, kind: DepKind) -> usize {
        let Some(data) = &self.data else { return 0 };
        let Some(prev_index) = data.previous.node_to_index_opt(node) else { return 0 };
        let suspects = data.refined.get().unwrap();
        let mut count = 0;
        read_deps(|task_deps| {
            let TaskDepsRef::Allow(deps) = task_deps else { panic!("expected a task") };
            let reads = &mut deps.lock().reads;
            for dep in data.previous.edge_targets_from(prev_index) {
                if !suspects.is_suspect[dep.as_usize()]
                    && data.previous.index_to_node(dep).kind == kind
                {
                    let index = DepNodeIndex::from_u32(dep.as_u32());
                    reads.insert(index, &data.read_recorder_pool);
                    count += 1;
                }
            }
        });
        count
    }

    /// Experimental push mode: at the end of the session, before the dep graph is finished,
    /// carries the previous-session nodes that are still live over into the new graph. Live
    /// means reachable, along previous edges, from a node colored in this session; nodes that
    /// were re-executed contribute their new edges (whose targets were all read, so colored).
    /// Unreachable nodes are dropped, as they would be without push mode. Side effects of live
    /// nodes that were never marked are replayed.
    pub fn push_finish<'tcx>(&self, tcx: TyCtxt<'tcx>) {
        let Some(data) = &self.data else { return };
        if !data.current.encoder.identity() {
            return;
        }
        let _prof_timer = tcx.prof.generic_activity("push_dg_finish");
        if data.current.encoder.delta() {
            self.push_propagate(tcx);
            data.finish_delta(tcx);
            return;
        }
        let start = std::time::Instant::now();
        let prev = &*data.previous;
        let n = prev.index_space_len();
        let idx = SerializedDepNodeIndex::from_usize;
        let encoder = &data.current.encoder;
        let suspects = data.suspects();

        let mut live = vec![false; n];
        let mut stack: Vec<u32> = Vec::new();
        for i in 0..n {
            if !matches!(data.colors.get(idx(i)), DepNodeColor::Unknown) {
                live[i] = true;
                if !encoder.is_prev_encoded(idx(i)) {
                    stack.push(i as u32);
                }
            }
        }
        let touched = stack.len();
        let (mut reached, mut violations) = (0usize, 0usize);
        while let Some(x) = stack.pop() {
            for t in prev.edge_targets_from(idx(x as usize)) {
                let t = t.as_usize();
                if live[t] {
                    continue;
                }
                // Only nodes that are green by construction can be reached without having been
                // marked: marked green nodes have marked dependencies, and fast-path green
                // nodes have only green-by-construction dependencies.
                if suspects.is_none_or(|s| s.is_suspect[t]) {
                    violations += 1;
                    continue;
                }
                live[t] = true;
                reached += 1;
                stack.push(t as u32);
            }
        }

        // Replay the side effects of live nodes that were never marked.
        let mut replayed = 0usize;
        for i in 2..n {
            if live[i]
                && prev.index_to_node(idx(i)).kind == DepKind::SideEffect
                && matches!(data.colors.get(idx(i)), DepNodeColor::Unknown)
            {
                data.force_side_effect(tcx, idx(i));
                replayed += 1;
            }
        }

        let mut carried = 0usize;
        let mut edge_buf = Vec::new();
        for i in 2..n {
            if !live[i] || encoder.is_prev_encoded(idx(i)) {
                continue;
            }
            let index = DepNodeIndex::from_usize(i);
            match data.colors.try_set_color(idx(i), DesiredColor::Green { index }) {
                TrySetColorResult::Success | TrySetColorResult::AlreadyGreen { .. } => {}
                TrySetColorResult::AlreadyRed => continue,
            }
            encoder.send_carried(idx(i), &mut edge_buf);
            carried += 1;
        }

        if violations > 0 {
            eprintln!("PUSH-DG: {violations} edges from live nodes to suspect unmarked nodes");
        }
        if push_stats_enabled() {
            eprintln!(
                "PUSH-DG finish: {:?}; touched {touched}, reached unmarked {reached}, dropped {}, \
                 side effects replayed {replayed}, carried over {carried}",
                start.elapsed(),
                live.iter().filter(|&&l| !l).count(),
            );
        }
    }
}

/// The dependents of previous-session nodes.
enum Dependents<'a> {
    Built(Vec<u32>, Vec<u32>),
    Stored(&'a DepGraphStore),
}

impl<'a> Dependents<'a> {
    fn new(prev: &'a SerializedDepGraph) -> Self {
        match &prev.store {
            Some(store) => Dependents::Stored(store),
            None => {
                let (offsets, dependents) = build_dependents(prev);
                Dependents::Built(offsets, dependents)
            }
        }
    }

    fn for_each(
        &self,
        prev: &SerializedDepGraph,
        i: usize,
        skip: impl Fn(usize) -> bool,
        mut f: impl FnMut(usize),
    ) {
        match self {
            Dependents::Built(offsets, dependents) => {
                for &d in &dependents[offsets[i] as usize..offsets[i + 1] as usize] {
                    if !skip(d as usize) {
                        f(d as usize)
                    }
                }
            }
            Dependents::Stored(store) => store.for_each_dependent(prev, i as u32, skip, f),
        }
    }
}

impl DepGraphData {
    /// Delta mode: updates the reference counts for the nodes written in this session, and
    /// drops the nodes that nothing depends on any more and that were not used in this session.
    /// Only looks at changed nodes, at nodes without dependents and at what gets dropped.
    fn finish_delta<'tcx>(&self, tcx: TyCtxt<'tcx>) {
        let start = std::time::Instant::now();
        let prev = &*self.previous;
        let n = prev.index_space_len();
        let store = prev.store.as_ref().unwrap();
        let idx = SerializedDepNodeIndex::from_u32;
        let unknown = |i: u32| {
            (i as usize) < n
                && matches!(self.colors.get(idx(i)), DepNodeColor::Unknown)
                && prev.index_to_node(idx(i)).kind != DepKind::Null
        };

        // Changes of the reference counts in this session.
        let mut counts: FxHashMap<u32, i32> = FxHashMap::default();
        let mut candidates: Vec<u32> = Vec::new();
        let changes = self.current.encoder.take_changes();
        let mut at = 0;
        let mut old: Vec<u32> = Vec::new();
        for &(node, len) in &changes.nodes {
            let mut new = changes.edges[at..at + len as usize].to_vec();
            at += len as usize;
            let mut phases = ((node as usize) < n
                && prev.index_to_node(idx(node)).kind == DepKind::Metadata)
                .then(Phases::start);
            old.clear();
            if (node as usize) < n {
                old.extend(prev.edge_targets_from(idx(node)).map(|t| t.as_u32()));
            }
            old.sort_unstable();
            new.sort_unstable();
            let mut removed = Vec::new();
            diff_sorted(&old, &new, |t| removed.push(t), |t| *counts.entry(t).or_default() += 1);
            for t in removed {
                *counts.entry(t).or_default() -= 1;
                candidates.push(t);
            }
            if let Some(phases) = &mut phases {
                phases.done("dependency list: compare with the old one");
            }
        }

        // Suspect nodes that nothing asked for have no valid result.
        let mut dropped: FxHashSet<u32> = FxHashSet::default();
        let mut stack: Vec<u32> = Vec::new();
        for &i in &self.suspects().unwrap().list {
            if unknown(i) && dropped.insert(i) {
                stack.push(i);
            }
        }
        let suspects = stack.len();
        let mut roots = 0usize;
        candidates.extend(store.roots().inspect(|_| roots += 1));
        for i in candidates {
            if unknown(i)
                && store.ref_count(i) + counts.get(&i).copied().unwrap_or(0) == 0
                && dropped.insert(i)
            {
                stack.push(i);
            }
        }
        while let Some(i) = stack.pop() {
            for t in prev.edge_targets_from(idx(i)) {
                let t = t.as_u32();
                let count = counts.entry(t).or_default();
                *count -= 1;
                let count = store.ref_count(t) + *count;
                assert!(
                    count >= 0,
                    "negative reference count for {:?}",
                    prev.index_to_node(idx(t))
                );
                if count == 0 && unknown(t) && dropped.insert(t) {
                    stack.push(t);
                }
            }
        }

        // Replay the side effects of live nodes that were never marked.
        let mut replayed = 0usize;
        for i in prev.nodes_of_kind(DepKind::SideEffect) {
            if unknown(i.as_u32()) && !dropped.contains(&i.as_u32()) {
                self.force_side_effect(tcx, i);
                replayed += 1;
            }
        }

        if rustc_data_structures::incr_experiments::verify() {
            self.verify_delta(&changes, &dropped);
        }
        if push_stats_enabled() {
            eprintln!(
                "DG-DELTA finish: {:?}; written {} nodes / {} edges, count changes {}, roots \
                 checked {roots}, suspects dropped {suspects}, dropped {}, side effects replayed \
                 {replayed}, previous delta {} nodes / {} KB / {} dropped",
                start.elapsed(),
                changes.nodes.len(),
                changes.edges.len(),
                counts.len(),
                dropped.len(),
                store.records.len(),
                store.delta_records.len() >> 10,
                store.dropped.len(),
            );
        }
        #[allow(rustc::potential_query_instability)] // sorted
        let mut drops: Vec<u32> = dropped.iter().copied().collect();
        drops.sort_unstable();
        self.current.encoder.set_drops(drops);
        let _ = self.delta_dropped.set(dropped);
    }

    /// Compares the result of reference counting with a full reachability pass.
    fn verify_delta(&self, changes: &super::serialized::Changes, dropped: &FxHashSet<u32>) {
        let prev = &*self.previous;
        let n = prev.index_space_len();
        let idx = SerializedDepNodeIndex::from_usize;
        let mut rewritten = vec![false; n];
        let mut live = vec![false; n];
        let mut stack = Vec::new();
        let mark = |i: usize, stack: &mut Vec<usize>, live: &mut Vec<bool>| {
            if i < n && !live[i] {
                live[i] = true;
                stack.push(i);
            }
        };
        let mut at = 0;
        for &(node, len) in &changes.nodes {
            if (node as usize) < n {
                rewritten[node as usize] = true;
            }
            for &t in &changes.edges[at..at + len as usize] {
                mark(t as usize, &mut stack, &mut live);
            }
            at += len as usize;
        }
        for i in 2..n {
            if !matches!(self.colors.get(idx(i)), DepNodeColor::Unknown) {
                mark(i, &mut stack, &mut live);
            }
        }
        while let Some(i) = stack.pop() {
            if !rewritten[i] {
                for t in prev.edge_targets_from(idx(i)) {
                    mark(t.as_usize(), &mut stack, &mut live);
                }
            }
        }
        let (mut leaked, mut lost, mut total) = (0, 0, 0);
        for i in 2..n {
            if prev.index_to_node(idx(i)).kind == DepKind::Null {
                assert!(!live[i], "edge to a dropped node {i}");
                continue;
            }
            total += live[i] as usize;
            let kept = !dropped.contains(&(i as u32));
            leaked += (kept && !live[i]) as usize;
            lost += (!kept && live[i]) as usize;
        }
        eprintln!(
            "DG-DELTA verify: live {total}, kept but unreachable {leaked}, dropped but live {lost}"
        );
        assert_eq!(lost, 0);
    }
}
