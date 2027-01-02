use std::ops::Range;
use std::{iter, mem};

use thin_vec::ThinVec;

use crate::search_graph::{InputId, PathKind, PathsToNested};

#[derive(Debug, Clone, Copy)]
struct Chunk {
    first: InputId,
    offset: u32,
}

/// The nested goals of each stack entry and the path from the
/// stack entry to that nested goal.
///
/// They are used when checking whether reevaluating a global cache
/// would encounter a cycle or use a provisional cache entry given the
/// current search graph state. We need to disable the global cache
/// in this case as it could otherwise result in behavioral differences.
/// Cycles can impact behavior. The cycle ABA may have different final
/// results from a the cycle BAB depending on the cycle root.
///
/// We only start tracking nested goals once we've either encountered
/// overflow or a solver cycle. This is a performance optimization to
/// avoid tracking nested goals on the happy path.
#[derive(Debug, Default, Clone)]
pub(super) struct NestedGoals {
    chunks: ThinVec<Chunk>,
    paths: ThinVec<PathsToNested>,
}

impl NestedGoals {
    pub(super) fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.paths.len()
    }

    pub(super) fn shrink_to_fit(&mut self) {
        self.chunks.shrink_to_fit();
        self.paths.shrink_to_fit();
    }

    fn chunk_range(&self, index: usize) -> Range<usize> {
        let end = self.chunks.get(index + 1).map_or(self.len(), |c| c.offset as usize);
        self.chunks[index].offset as usize..end
    }

    fn position(&self, id: InputId) -> Option<usize> {
        let index = self.chunks.partition_point(|c| c.first <= id).checked_sub(1)?;
        let range = self.chunk_range(index);
        let pos = range.start + (id.as_usize() - self.chunks[index].first.as_usize());
        range.contains(&pos).then_some(pos)
    }

    pub(super) fn get(&self, id: InputId) -> Option<PathsToNested> {
        self.position(id).map(|pos| self.paths[pos])
    }

    pub(super) fn contains(&self, id: InputId) -> bool {
        self.position(id).is_some()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InputId, PathsToNested)> + '_ {
        self.chunks.iter().enumerate().flat_map(|(index, chunk)| {
            let paths = &self.paths[self.chunk_range(index)];
            paths.iter().enumerate().map(|(i, &paths)| (chunk.first + i, paths))
        })
    }

    pub(super) fn insert(&mut self, id: InputId, paths: PathsToNested) {
        if let Some(pos) = self.position(id) {
            self.paths[pos] |= paths;
        } else {
            self.merge(iter::once((id, paths)));
        }
    }

    /// Adds the nested goals of a nested goal, given that the path `step_kind` from this goal
    /// to the parent goal.
    ///
    /// If the path from this goal to the nested goal is inductive, the paths from this goal
    /// to all nested goals of that nested goal are also inductive. Otherwise the paths are
    /// the same as for the child.
    pub(super) fn extend_from_child(&mut self, step_kind: PathKind, child: &NestedGoals) {
        self.merge(child.iter().map(|(id, paths)| (id, paths.extend_with(step_kind))));
    }

    fn merge(&mut self, new: impl Iterator<Item = (InputId, PathsToNested)>) {
        let old = mem::take(self);
        let mut old = old.iter().peekable();
        let mut new = new.peekable();
        while let Some(id) = [old.peek(), new.peek()].into_iter().flatten().map(|g| g.0).min() {
            let mut paths = PathsToNested::empty();
            for next in [old.next_if(|g| g.0 == id), new.next_if(|g| g.0 == id)] {
                paths |= next.map_or(PathsToNested::empty(), |g| g.1);
            }
            self.push(id, paths);
        }
    }

    fn push(&mut self, id: InputId, paths: PathsToNested) {
        let offset = self.len();
        if self.chunks.last().is_none_or(|c| c.first + (offset - c.offset as usize) != id) {
            self.chunks.push(Chunk { first: id, offset: offset as u32 });
        }
        self.paths.push(paths);
    }
}
