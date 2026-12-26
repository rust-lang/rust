//! Computes loan-liveness through parallel propagation across the localized constraint graph.
//!
//! There are two different types of edges in which loans can propagate:
//! - Subset edges are derived from region constraints, either at specific program points or,
//!   in some cases, at all program points.
//! - Liveness edges arise from flow of loans between two adjacent program points, based on
//!   region liveness and variance.
//!
//! A loan propagate across pairs of a region and a point; we eventually care at
//! exactly which program points a loan has reached.
//!
//! Each loan *can* propagate independently, this is what [`LocalizedConstraintGraph::traverse`]
//! does.
//!
//! Processing loans independently is generally inefficient, since multiple loans often
//! flow through the same regions at the same points. Therefore, it is typically more
//! efficient to process several loans in a single batch, which is what
//! [`BatchedLoanLiveness`] does.
//!
//! The current architecture can effectively be thought of as a set of two queues of
//! pending pairs of a region and a basic block, one for forward-propagating loans
//! and one for backwards-propagating loans. For each region/block pair, loans are
//! propagated internally first, and then to adjacent pairs through the two edges
//! listed above.
//!
//! For a set of loans (currently 64 at a time), we initially seed the borrow location for each to be
//! processed in the forward queue. We then process all registered region/block pairs in reverse
//! post-order, registering new pairs as we go. After processing the forward queue, we then process
//! the reverse queue until it is empty. We then repeat processing the forward and reverse queues
//! alternating until no new loan propagating occurs.
//!
//! Each set of loans are processed independently, sequentially.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rustc_data_structures::fx::FxHashMap;
use rustc_index::bit_set::GrowableBitSet;
use rustc_index::{IndexSlice, IndexVec};
use rustc_middle::mir::{BasicBlock, Body};
use rustc_middle::ty::RegionVid;
use rustc_mir_dataflow::points::{DenseLocationMap, PointIndex};

use self::loan_set::{BATCH_SIZE, LoanSet};
use crate::BorrowSet;
use crate::dataflow::BorrowIndex;
use crate::polonius::ConstraintDirection::{self, Backward, Bidirectional, Forward};
#[cfg(debug_assertions)]
use crate::polonius::liveness::CachedLivenessSource;
use crate::polonius::{
    DeferredRegionLiveness, LiveLoans, LiveRegionVariances, LocalizedConstraintGraph,
};
#[cfg(debug_assertions)]
use crate::polonius::{LocalizedConstraintGraphVisitor, LocalizedNode};
use crate::region_infer::values::LivenessValues;
use crate::type_check::liveness::LivenessComputation;
use crate::universal_regions::UniversalRegions;

mod loan_set;
#[cfg(test)]
mod tests;

rustc_index::newtype_index! {
    #[orderable]
    struct RegionInBlockIndex {}
}

rustc_index::newtype_index! {
    #[orderable]
    struct BlockIndex {}
}

impl BlockIndex {
    /// The index of `point` within `block`.
    fn from_point(point: PointIndex, block: BasicBlock, location_map: &DenseLocationMap) -> Self {
        let entry = location_map.entry_point(block);
        BlockIndex::from_usize(point.as_usize() - entry.as_usize())
    }
}

/// A worklist of pairs: a priority queue that holds a pair at most once.
struct Queue {
    heap: BinaryHeap<Reverse<(u32, RegionInBlockIndex)>>,
    queued: GrowableBitSet<RegionInBlockIndex>,
}

impl Queue {
    fn new() -> Queue {
        Queue { heap: BinaryHeap::new(), queued: GrowableBitSet::new_empty() }
    }

    fn push(&mut self, region_block: RegionInBlockIndex, priority: u32) {
        if self.queued.insert(region_block) {
            self.heap.push(Reverse((priority, region_block)));
        }
    }

    fn pop(&mut self) -> Option<RegionInBlockIndex> {
        let Reverse((_, region_block)) = self.heap.pop()?;
        self.queued.remove(region_block);
        Some(region_block)
    }

    fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    fn clear(&mut self) {
        self.heap.clear();
        self.queued.clear();
    }
}

/// The loans of the batch that have reached one region within one basic block: per point of the
/// block, the loans reached so far, and among those, the ones not yet propagated onwards.
struct RegionInBlock {
    region: RegionVid,
    block: BasicBlock,
    universal: bool,
    /// The direction the region's liveness edges flow in.
    direction: ConstraintDirection,
    /// The offset to pending/propagated loans in `BatchedLoanLiveness.loans`.
    loans_offset: usize,
    block_len: usize,
}

/// The computed loans for a single `RegionInBlock`.
struct RegionInBlockLoans<'a> {
    /// Incoming loan data that has not yet been propagated.
    pending: &'a mut IndexSlice<BlockIndex, LoanSet>,
    /// Loans that have already been propagated within and out of the block.
    propagated: &'a mut IndexSlice<BlockIndex, LoanSet>,
}

impl RegionInBlockLoans<'_> {
    /// Records newly reached loans and returns whether anything needs propagating.
    #[inline]
    fn insert_pending(&mut self, point: BlockIndex, loans: LoanSet) -> bool {
        let new = loans.difference(self.propagated[point]);
        if !new.is_empty() {
            self.pending[point].insert(new);
            self.propagated[point].insert(new);
        }
        !new.is_empty()
    }
}

/// Computes the points at which every loan is live. See module documentation for
/// details on the general shape of the algorithm.
pub(super) struct BatchedLoanLiveness<'a, 'tcx> {
    body: &'a Body<'tcx>,
    location_map: &'a DenseLocationMap,
    graph: &'a LocalizedConstraintGraph,
    universal_regions: &'a UniversalRegions<'tcx>,

    /// The position of each block in a reverse postorder of the CFG.
    rpo_index: IndexVec<BasicBlock, u32>,

    /// The queue of pairs that have loans pending propagation.
    ///
    /// The order in which pairs a processed matters a lot. Because the loans of
    /// a batch enter the graph at different points, we want to process pairs in
    /// such a way that we can *share* work across multiple loans. We do this by
    /// ordering pairs in rpo, so that the earliest loan(s) propagate forward as
    /// much as needed (picking up any new loans as they go), and then propagate
    /// backwards as much as needed (also picking up any new loans as they go).
    ///
    /// These toward directions alternative since subset edges propagate loans
    /// between regions and different regions may flow loans in different
    /// directions.
    ///
    /// FIXME: a bucket queue over the reverse postorder index would make this
    /// O(1) per operation.
    forward_queue: Queue,
    backward_queue: Queue,

    liveness: &'a mut LivenessValues,
    live_region_variances: &'a mut LiveRegionVariances,

    deferred_region_liveness: DeferredRegionLiveness<'tcx>,
    comp: LivenessComputation<'a, 'tcx>,

    /// The direction of each reached region's liveness edges, computed on the first touch.
    directions: IndexVec<RegionVid, Option<ConstraintDirection>>,

    /// What the current batch has reached, per `(region, block)` pair.
    region_blocks: IndexVec<RegionInBlockIndex, RegionInBlock>,
    region_block_indices: FxHashMap<(RegionVid, BasicBlock), RegionInBlockIndex>,

    /// The set of pending/propagated loans. Reused across batches and indexed
    /// by `RegionInBlock.offset`.
    loans: Vec<LoanSet>,
}

impl<'a, 'tcx> BatchedLoanLiveness<'a, 'tcx> {
    pub(super) fn new(
        body: &'a Body<'tcx>,
        location_map: &'a DenseLocationMap,
        liveness: &'a mut LivenessValues,
        graph: &'a LocalizedConstraintGraph,
        live_region_variances: &'a mut LiveRegionVariances,
        universal_regions: &'a UniversalRegions<'tcx>,
        deferred_region_liveness: DeferredRegionLiveness<'tcx>,
        comp: LivenessComputation<'a, 'tcx>,
    ) -> Self {
        let mut rpo_index = IndexVec::from_elem_n(u32::MAX, body.basic_blocks.len());
        for (i, &block) in body.basic_blocks.reverse_postorder().iter().enumerate() {
            rpo_index[block] = i as u32;
        }
        // Blocks unreachable from the start are not in the reverse postorder; order them last.
        let mut next = body.basic_blocks.reverse_postorder().len() as u32;
        for index in rpo_index.iter_mut() {
            if *index == u32::MAX {
                *index = next;
                next += 1;
            }
        }

        BatchedLoanLiveness {
            location_map,
            body,
            graph,
            universal_regions,
            rpo_index,
            forward_queue: Queue::new(),
            backward_queue: Queue::new(),
            loans: Vec::new(),

            liveness,
            live_region_variances,
            deferred_region_liveness,
            comp,
            directions: IndexVec::new(),
            region_blocks: IndexVec::new(),
            region_block_indices: FxHashMap::default(),
        }
    }

    /// Traverses the graph once per batch of loans, and returns the points at which each loan is
    /// live: the points it reaches a live region at.
    pub(super) fn compute_live_loans(&mut self, borrow_set: &BorrowSet<'tcx>) -> LiveLoans {
        let num_loans = borrow_set.len();
        let mut live_loans = LiveLoans::new(self.location_map.num_points(), num_loans);

        let mut pending_buf = IndexVec::new();
        let mut liveness_buf = GrowableBitSet::new_empty();

        for batch_start in (0..num_loans).step_by(BATCH_SIZE) {
            // Each loan of the batch enters the graph at the region and point it is introduced
            // at, with its own bit.
            for bit in 0..BATCH_SIZE.min(num_loans - batch_start) {
                let loan = &borrow_set[BorrowIndex::from_usize(batch_start + bit)];
                let start = loan.reserve_location;
                let point = self.location_map.point_from_location(start);
                let region = loan.region;
                let block = start.block;

                self.insert_pending_loans_and_queue_forward(
                    region,
                    block,
                    BlockIndex::from_point(point, block, self.location_map),
                    LoanSet::single(bit),
                );
            }

            loop {
                while let Some(region_block) = self.forward_queue.pop() {
                    self.process(
                        region_block,
                        &mut live_loans,
                        batch_start,
                        &mut pending_buf,
                        &mut liveness_buf,
                    );
                }
                if self.backward_queue.is_empty() {
                    break;
                }
                while let Some(region_block) = self.backward_queue.pop() {
                    self.process(
                        region_block,
                        &mut live_loans,
                        batch_start,
                        &mut pending_buf,
                        &mut liveness_buf,
                    );
                }
                if self.forward_queue.is_empty() {
                    break;
                }
            }

            self.region_blocks.raw.clear();
            self.region_block_indices.clear();
            self.loans.clear();
            self.forward_queue.clear();
            self.backward_queue.clear();
        }

        #[cfg(debug_assertions)]
        debug_check_against_dfs(
            self.body,
            self.liveness,
            self.graph,
            self.live_region_variances,
            self.universal_regions,
            borrow_set,
            &live_loans,
        );

        live_loans
    }

    /// Process a single region/block pair. This propagates loans within the
    /// block first, and then to adjacent pairs.
    fn process(
        &mut self,
        region_block: RegionInBlockIndex,
        live_loans: &mut LiveLoans,
        batch_start: usize,

        // It might seem tempting to remove these. However, the allocations avoided
        // by keeping these around can be up to 20% on some benchmarks.
        pending_buf: &mut IndexVec<BlockIndex, LoanSet>,
        liveness_buf: &mut GrowableBitSet<BlockIndex>,
    ) {
        let state = &self.region_blocks[region_block];
        let region = state.region;
        let block = state.block;
        let universal = state.universal;
        let direction = state.direction;
        let block_len = state.block_len;

        let entry = self.location_map.entry_point(block);
        let terminator = PointIndex::from_usize(entry.as_usize() + block_len - 1);

        let pending_slice = self.loans_mut(region_block).pending;
        if pending_slice.iter().all(|loans| loans.is_empty()) {
            return;
        }

        // Take the pending loans into the shared propagation buffer.
        let pending = &mut *pending_buf;
        pending.raw.clear();
        pending.raw.extend_from_slice(&pending_slice.raw);
        pending_slice.raw.fill(LoanSet::EMPTY);

        // It may seem weird to recompute this liveness every time process is
        // called for this `RegionInBlock`, but turns out this is the most
        // efficient both in instructions and memory compared to both eagerly
        // computing at creation *or* lazily computing and caching for later.
        let liveness = &mut *liveness_buf;
        liveness.clear();
        liveness.ensure(block_len);
        if universal {
            liveness.insert_range(BlockIndex::ZERO..BlockIndex::from_usize(block_len));
        } else if let Some(live_points) = self.liveness.points().row(region) {
            for interval in live_points.iter_intervals() {
                if interval.last < entry {
                    continue;
                }
                if interval.start > terminator {
                    break;
                }
                let block_start =
                    interval.start.as_usize().max(entry.as_usize()) - entry.as_usize();
                let block_end =
                    interval.last.as_usize().min(terminator.as_usize()) + 1 - entry.as_usize();
                liveness.insert_range(
                    BlockIndex::from_usize(block_start)..BlockIndex::from_usize(block_end),
                );
            }
        }

        // We first need to propagate the loans within the block.

        let block_loans = pending;
        if matches!(direction, Forward | Bidirectional) {
            let mut previous = LoanSet::EMPTY;
            for (block_index, loans) in block_loans.iter_enumerated_mut() {
                if liveness.contains(block_index) {
                    loans.insert(previous);
                }
                previous = *loans;
            }
        }
        if matches!(direction, Backward | Bidirectional) {
            let mut carry = LoanSet::EMPTY;
            for (block_index, loans) in block_loans.iter_enumerated_mut().rev() {
                loans.insert(carry);
                carry = if liveness.contains(block_index) { *loans } else { LoanSet::EMPTY };
            }
        }

        // At this point, we have propagated the loans *within* this block.
        // So, mark this as immutable so we don't accidentally modify it.
        let block_loans = &*block_loans;

        let propagated = self.loans_mut(region_block).propagated;
        for (block_index, &loans) in block_loans.iter_enumerated() {
            propagated[block_index].insert(loans);
            if !liveness.contains(block_index) {
                continue;
            }
            for bit in loans.iter() {
                live_loans.insert(
                    entry + block_index.index(),
                    BorrowIndex::from_usize(batch_start + bit),
                );
            }
        }

        // The liveness edges leaving the block: to the entry point of the
        // successor blocks, and to the terminator of the predecessor blocks.

        let start_live = liveness.contains(BlockIndex::ZERO);

        let last = BlockIndex::from_usize(block_len - 1);
        if matches!(direction, Forward | Bidirectional) && !block_loans[last].is_empty() {
            for successor in self.body[block].terminator.successors() {
                let successor_entry = self.location_map.entry_point(successor);
                if !self.liveness.is_live_at_point(region, successor_entry) {
                    continue;
                }
                self.insert_pending_loans_and_queue_forward(
                    region,
                    successor,
                    BlockIndex::from_usize(0),
                    block_loans[last],
                );
            }
        }
        if matches!(direction, Backward | Bidirectional)
            && !block_loans[BlockIndex::ZERO].is_empty()
            && start_live
        {
            for &predecessor in &self.body.basic_blocks.predecessors()[block] {
                let point =
                    self.location_map.point_from_location(self.body.terminator_loc(predecessor));
                self.insert_pending_loans_and_queue_backward(
                    region,
                    predecessor,
                    BlockIndex::from_point(point, predecessor, self.location_map),
                    block_loans[BlockIndex::ZERO],
                );
            }
        }

        // The subset edges. Logical edges hold at all points; physical edges
        // hold at only some points.

        for successor_region in self.graph.logical_successors(region) {
            // This unfortunately too hot to just call `insert_pending_loans_and_queue_forward`
            // for each block index
            let region_block = self.region_block(successor_region, block);
            let mut successor_loans = self.loans_mut(region_block);
            let mut any_new = false;
            for (block_index, &loans) in block_loans.iter_enumerated() {
                any_new |= successor_loans.insert_pending(block_index, loans);
            }
            if any_new {
                self.forward_queue.push(region_block, self.rpo_index[block]);
            }
        }
        // The points with physical edges are sorted, so we can jump to this block's range.
        let physical_points = self.graph.physical_points(region);
        let start = physical_points.partition_point(|&point| point < entry);
        for &point in &physical_points[start..] {
            if point > terminator {
                break;
            }
            let loans = block_loans[BlockIndex::from_point(point, block, self.location_map)];
            if loans.is_empty() {
                continue;
            }
            for successor_region in self.graph.physical_successors(region, point) {
                self.insert_pending_loans_and_queue_forward(
                    successor_region,
                    block,
                    BlockIndex::from_point(point, block, self.location_map),
                    loans,
                );
            }
        }
    }

    fn insert_pending_loans_and_queue_forward(
        &mut self,
        region: RegionVid,
        block: BasicBlock,
        block_index: BlockIndex,
        loans: LoanSet,
    ) {
        let region_block = self.region_block(region, block);
        if self.insert_pending_loans_at(region_block, block_index, loans) {
            self.forward_queue.push(region_block, self.rpo_index[block]);
        }
    }

    fn insert_pending_loans_and_queue_backward(
        &mut self,
        region: RegionVid,
        block: BasicBlock,
        block_index: BlockIndex,
        loans: LoanSet,
    ) {
        let region_block = self.region_block(region, block);
        if self.insert_pending_loans_at(region_block, block_index, loans) {
            self.backward_queue
                .push(region_block, (self.rpo_index.len() as u32) - 1 - self.rpo_index[block]);
        }
    }

    /// For a given `RegionInBlockIndex` and `BlockIndex`, mark the provided set
    /// of loans as pending-live. Return `true` if there are new loans to
    /// propagate in this block.
    fn insert_pending_loans_at(
        &mut self,
        region_block: RegionInBlockIndex,
        block_index: BlockIndex,
        loans: LoanSet,
    ) -> bool {
        self.loans_mut(region_block).insert_pending(block_index, loans)
    }

    /// Converts the flat arena layout into two disjoint, typed views.
    #[inline]
    fn loans_mut(&mut self, pair: RegionInBlockIndex) -> RegionInBlockLoans<'_> {
        let state = &self.region_blocks[pair];
        let data = &mut self.loans[state.loans_offset..state.loans_offset + 2 * state.block_len];
        let (pending, propagated) = data.split_at_mut(state.block_len);
        RegionInBlockLoans {
            pending: IndexSlice::from_raw_mut(pending),
            propagated: IndexSlice::from_raw_mut(propagated),
        }
    }

    /// The index of the `(region, block)` pair, creating its state if this is
    /// the first time the batch reaches the region in this block.
    fn region_block(&mut self, region: RegionVid, block: BasicBlock) -> RegionInBlockIndex {
        *self.region_block_indices.entry((region, block)).or_insert_with(|| {
            let universal = self.universal_regions.is_universal_region(region);

            // The first time any loan reaches `region`: computes the liveness that was deferred for it,
            // since everything below reads this region's liveness and variance, and the direction of its
            // liveness edges.
            let direction = *self.directions.get_or_insert_with(region, || {
                self.deferred_region_liveness.ensure_deferred_liveness(
                    region,
                    self.universal_regions,
                    self.liveness,
                    self.live_region_variances,
                    &mut self.comp,
                );
                if universal {
                    Forward
                } else {
                    self.live_region_variances
                        .get(region)
                        .copied()
                        .flatten()
                        .unwrap_or(ConstraintDirection::Bidirectional)
                }
            });

            let block_len = self.body[block].statements.len() + 1;
            let offset = self.loans.len();
            self.loans.resize(offset + 2 * block_len, LoanSet::EMPTY);
            let region_block = self.region_blocks.push(RegionInBlock {
                region,
                block,
                universal,
                direction,
                loans_offset: offset,
                block_len,
            });
            region_block
        })
    }
}

/// Recomputes loan liveness with the node-by-node DFS and checks that it agrees with the batched
/// traversal.
///
/// The two are meant to be the same least fixpoint of the same edge relation, and the DFS is still
/// around for the polonius MIR dumps, so a debug-assertions build can afford to check that claim on
/// every body it compiles rather than leaving the two implementations to drift. It is not cheap --
/// it is the per-loan traversal this module exists to replace -- so it is `debug_assertions` only.
#[cfg(debug_assertions)]
fn debug_check_against_dfs<'tcx>(
    body: &Body<'tcx>,
    liveness: &LivenessValues,
    graph: &LocalizedConstraintGraph,
    live_region_variances: &LiveRegionVariances,
    universal_regions: &UniversalRegions<'tcx>,
    borrow_set: &BorrowSet<'tcx>,
    live_loans: &LiveLoans,
) {
    struct DfsVisitor {
        live_loans: LiveLoans,
    }

    impl LocalizedConstraintGraphVisitor for DfsVisitor {
        fn on_node_traversed(&mut self, loan: BorrowIndex, node: LocalizedNode, is_live: bool) {
            if is_live {
                self.live_loans.insert(node.point, loan)
            }
        }
    }

    let mut liveness_source =
        CachedLivenessSource { live_region_variances, universal_regions, liveness };
    let mut visitor =
        DfsVisitor { live_loans: LiveLoans::new(live_loans.num_points(), borrow_set.len()) };
    graph.traverse(body, borrow_set, liveness.location_map(), &mut liveness_source, &mut visitor);

    for (loan, _) in borrow_set.iter_enumerated() {
        if let Some(point) = live_loans.first_difference(&visitor.live_loans, loan) {
            panic!(
                "batched and DFS loan liveness disagree for {loan:?} at {:?}: {} vs {}",
                liveness.location_map().to_location(point),
                live_loans.contains(point, loan),
                visitor.live_loans.contains(point, loan),
            );
        }
    }
}
