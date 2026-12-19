use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::graph::reversed::ReversedGraph;
use rustc_data_structures::graph::vec_graph::VecGraph;
use rustc_data_structures::graph::{DirectedGraph, depth_first_search};
use rustc_index::IndexVec;

use super::{DepNode, DepNodeIndex};

/// Append-only recording of the current session's dep graph.
#[derive(Clone)]
pub struct RetainedDepGraphRecorder {
    nodes: IndexVec<DepNodeIndex, Option<DepNode>>,
    edges: Vec<(DepNodeIndex, DepNodeIndex)>,
}

impl RetainedDepGraphRecorder {
    pub(crate) fn new(prev_node_count: usize) -> Self {
        let node_count = prev_node_count + prev_node_count / 4;
        let edge_count = 6 * node_count;

        Self { nodes: IndexVec::with_capacity(node_count), edges: Vec::with_capacity(edge_count) }
    }

    /// Adds `node` at its dep-graph index. Indices are allocated to threads in batches, so the
    /// index space is sparse and the slots skipped over hold no node.
    pub(crate) fn push(&mut self, index: DepNodeIndex, node: DepNode, edges: &[DepNodeIndex]) {
        let old_node = self.nodes.insert(index, node);
        debug_assert!(old_node.is_none());

        for &target in edges {
            self.edges.push((index, target));
        }
    }

    pub fn build(self) -> RetainedDepGraph {
        let indices = self
            .nodes
            .iter_enumerated()
            .filter_map(|(index, node)| node.map(|node| (node, index)))
            .collect();
        let inner = VecGraph::new(self.nodes.len(), self.edges);

        RetainedDepGraph { inner, nodes: self.nodes, indices }
    }
}

/// An in-memory copy of the current session's query dependency graph, which
/// is only enabled when `-Zquery-dep-graph` is set (for debugging/testing).
///
/// Normally, dependencies recorded during the current session are written to
/// disk and then forgotten, to avoid wasting memory on information that is
/// not needed when the compiler is working correctly.
pub struct RetainedDepGraph {
    pub inner: VecGraph<DepNodeIndex, true>,
    nodes: IndexVec<DepNodeIndex, Option<DepNode>>,
    pub indices: FxHashMap<DepNode, DepNodeIndex>,
}

impl RetainedDepGraph {
    pub fn node_data(&self, index: DepNodeIndex) -> &DepNode {
        self.nodes[index].as_ref().unwrap()
    }

    pub fn nodes(&self) -> Vec<&DepNode> {
        self.nodes.iter().flatten().collect()
    }

    pub fn edges(&self) -> Vec<(&DepNode, &DepNode)> {
        self.inner
            .iter_nodes()
            .flat_map(|s| self.inner.successors(s).iter().map(move |&t| (s, t)))
            .map(|(s, t)| (self.node_data(s), self.node_data(t)))
            .collect()
    }

    /// All nodes that can reach `node`.
    pub fn transitive_predecessors(&self, node: &DepNode) -> Vec<&DepNode> {
        if let Some(&index) = self.indices.get(node) {
            depth_first_search(ReversedGraph::new(&self.inner), index)
                .map(|s| self.node_data(s))
                .collect()
        } else {
            vec![]
        }
    }
}
