//@ revisions: current old
//@[old] compile-flags: -Znext-solver=coherence
//@ ignore-compare-mode-next-solver (explicit revisions)

pub struct Inner<T> {
    field: T,
}

unsafe impl<T> Send for Inner<T>
where
    T: Copy + Send,
{
}

// FIXME(#162274): The old auto-trait finder implementation
// did not work with the new trait solver, so the current impl
// is very limited and unsatisfactory.

//@ has no_redundancy/struct.Outer.html
//@[current] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<T> Send for Outer<T>where Inner<T>: Send,"
//@[old] has - '//*[@id="synthetic-implementations-list"]\
// //*[@class="impl"]//h3[@class="code-header"]' \
//   "impl<T> Send for Outer<T>where T: Copy + Send,"
pub struct Outer<T> {
    inner_field: Inner<T>,
}
