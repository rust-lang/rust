//@ edition: 2024
//@ known-bug: unknown
//@ revisions: current next
//@ [next] compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ compile-flags: -Zdeduplicate-diagnostics=yes

// FIXME: Both examples should compile. Checking an opaque's implied bounds
// inside a closure can impose a stronger requirement on its caller.

// We want to add implied bounds of an opaque's parent to the opaque itself.
// Unfortunately, this can be problematic when we later lose information that
// can/should be used to *prove* those bounds later.

// These examples are minimized from actual crates in #167852. However, slightly
// varying the fav_core example (in implied-bounds/projection-equality-outlives.rs),
// demonstrates the we already can have difficulty with this pattern.

// Reduced from fav_core. The closure returns an opaque.
trait Sets {
    type Set;
}

fn batch<'a, S: Sets, T>(_: &'a mut S, _: impl FnOnce(&'a mut S::Set) -> T) -> impl Sized {}

trait Ops {
    type Set;

    fn fetch(&self, set: &mut Self::Set) -> impl Sized;

    fn run<S: Sets<Set = Self::Set>>(&self, sets: &mut S) -> impl Sized {
        // `S` outlives the borrow of `sets`, so `S::Set` does too. Normalizing
        // `S::Set` to `Self::Set` loses that proof.
        batch(sets, |set| self.fetch(set))
    }
}

// Reduced from orx-concurrent-iter. The closure takes an opaque.
trait Chunk<T> {
    type Iter;

    fn pull(&mut self, iter: &Self::Iter) -> Option<impl Iterator<Item = T>>;
}

fn cloned<C: Chunk<&'static ()>>(
    chunk: &mut C,
    iter: &C::Iter,
) -> Option<impl Iterator<Item = ()>> {
    // `iter` gives us the required bound on `C::Iter`. Decomposing it
    // inside the closure requires all of `C` to outlive the borrow.
    chunk.pull(iter).map(|x| x.cloned())
}

fn main() {}
