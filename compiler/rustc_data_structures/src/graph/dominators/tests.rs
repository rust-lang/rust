use super::super::tests::TestGraph;
use super::*;
use crate::graph::DirectedGraph;

struct TestCase {
    name: &'static str,
    /// Start node.
    start: usize,
    /// List of edges: from -> to
    edges: &'static [(usize, usize)],
    /// Partial list of expected immediate dominators: v -> immediate dominator of v
    immediate_dominators: &'static [(usize, Option<usize>)],
}

/// Implements `dominates` in terms of `immediate_dominator`.
fn dominates(d: &Dominators<usize>, a: usize, mut b: usize) -> bool {
    assert!(d.is_reachable(a));
    assert!(d.is_reachable(b));
    while a != b {
        match d.immediate_dominator(b) {
            None => return false,
            Some(c) => b = c,
        }
    }
    true
}

#[test]
fn tests() {
    let test_cases = [
        TestCase {
            name: "diamond",
            start: 0,
            edges: &[(0, 1), (0, 2), (1, 3), (2, 3)],
            immediate_dominators: &[(0, None), (1, Some(0)), (2, Some(0)), (3, Some(0))],
        },
        // Figure 4 in "A Simple, Fast Dominance Algorithm"
        TestCase {
            name: "paper 1",
            start: 6,
            edges: &[(6, 5), (6, 4), (5, 1), (4, 2), (4, 3), (1, 2), (2, 3), (3, 2), (2, 1)],
            immediate_dominators: &[
                (0, None), // <-- note that 0 is not in graph
                (1, Some(6)),
                (2, Some(6)),
                (3, Some(6)),
                (4, Some(6)),
                (5, Some(6)),
                (6, None),
            ],
        },
        // Figure 2.4 in "Linear-Time Algorithms for Dominators and Related Problems"
        TestCase {
            name: "paper 2",
            start: 1,
            edges: &[
                (1, 2),
                (1, 3),
                (2, 3),
                (2, 7),
                (3, 4),
                (3, 6),
                (4, 5),
                (5, 4),
                (6, 7),
                (7, 8),
                (8, 5),
            ],
            immediate_dominators: &[
                (0, None),
                (1, None),
                (2, Some(1)),
                (3, Some(1)),
                (4, Some(1)),
                (5, Some(1)),
                (6, Some(3)),
                (7, Some(1)),
                (8, Some(7)),
            ],
        },
        TestCase {
            name: "small path 0",
            start: 0,
            edges: &[(0, 1)],
            immediate_dominators: &[(0, None), (1, Some(0))],
        },
        TestCase {
            name: "small path 0-1",
            start: 0,
            edges: &[(0, 1), (1, 2)],
            immediate_dominators: &[(0, None), (1, Some(0)), (2, Some(1))],
        },
        TestCase {
            name: "path 1-2-3",
            start: 1,
            edges: &[(1, 2), (2, 3)],
            immediate_dominators: &[(0, None), (1, None), (2, Some(1)), (3, Some(2))],
        },
        TestCase {
            name: "transitive dominator",
            start: 0,
            edges: &[
                // First tree branch.
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                // Second tree branch.
                (1, 5),
                (5, 6),
                // Third tree branch.
                (0, 7),
                // These links make 0 the dominator for 2 and 3.
                (7, 2),
                (5, 3),
            ],
            immediate_dominators: &[
                (2, Some(0)),
                (3, Some(0)), // This used to return Some(1).
            ],
        },
    ];

    for test_case in &test_cases {
        println!("{}", test_case.name);
        let graph = TestGraph::new(test_case.start, test_case.edges);
        let d = dominators(&graph);
        // Verify immediate dominators.
        for (v, i) in test_case.immediate_dominators.iter().copied() {
            assert_eq!(d.immediate_dominator(v), i);
        }
        // Verify dominates query.
        for a in 0..graph.num_nodes() {
            if !d.is_reachable(a) {
                continue;
            }
            for b in 0..graph.num_nodes() {
                if !d.is_reachable(b) {
                    continue;
                }
                assert_eq!(d.dominates(a, b), dominates(&d, a, b));
            }
        }
    }
}
